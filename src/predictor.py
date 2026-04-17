import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score
import os

class MissingDict(dict):
    __missing__ = lambda self, key: key

def make_predictions(data, predictors):
    """
    Trains the Random Forest and evaluates predictions.
    Splits data temporally (pre 2022 vs post 2022).
    """
    train = data[data["date"] < '2022-01-01']
    test = data[data["date"] >= '2022-01-01'] # Important: Include >= so we don't drop exact datetimes
    
    rf = RandomForestClassifier(n_estimators=50, min_samples_split=10, random_state=1)
    rf.fit(train[predictors], train["target"])
    preds = rf.predict(test[predictors])
    
    combined = pd.DataFrame(dict(actual=test["target"], predicted=preds), index=test.index)
    
    accuracy = accuracy_score(test["target"], preds)
    precision = precision_score(test["target"], preds, zero_division=0)
    
    return combined, accuracy, precision


def rolling_averages(group, cols, new_cols):
    """
    Calculates moving averages over a 3-match window to build form-based features
    """
    group = group.sort_values("date")
    rolling_stats = group[cols].rolling(3, closed='left').mean()
    group[new_cols] = rolling_stats
    group = group.dropna(subset=new_cols)
    return group


def prepare_data(df):
    """
    Cleans the raw matches dataframe and generates features
    """
    if "comp" in df.columns:
        del df["comp"]
    if "notes" in df.columns:
        del df["notes"]
        
    df["date"] = pd.to_datetime(df["date"])
    df["target"] = (df["result"] == "W").astype("int")
    
    # Feature Engineering categorical codes
    df["venue_code"] = df["venue"].astype("category").cat.codes
    df["opp_code"] = df["opponent"].astype("category").cat.codes
    df["hour"] = df["time"].str.replace(":.+", "", regex=True).astype("int")
    df["day_code"] = df["date"].dt.dayofweek
    
    return df


def engineer_rolling_features(df):
    """
    Constructs rolling averages over a 3-match window for each team,
    avoiding deprecated pandas apply methods.
    """
    cols = ["gf", "ga", "sh", "sot", "dist", "fk", "pk", "pkatt"]
    new_cols = [f"{c}_rolling" for c in cols]
    
    # Sort data correctly to ensure roll is applied chronologically per team
    df = df.sort_values(by=["team", "date"]).copy()
    
    # Compute rolling means grouped by team
    rolling = df.groupby("team")[cols].rolling(3, closed='left').mean()
    # Reset the team index level created by groupby rolling
    rolling = rolling.reset_index(level=0, drop=True)
    
    # Assign rolling features back to the dataframe
    df[new_cols] = rolling
    
    # Drop rows that don't have rolling features (e.g. first 3 matches)
    df = df.dropna(subset=new_cols)
    df.index = range(df.shape[0])
    
    return df, new_cols


def cross_match_validation(combined_df, matches_rolling):
    """
    Evaluates predictions by matching a team's prediction with its opponent's prediction.
    """
    combined_df = combined_df.merge(matches_rolling[["date", "team", "opponent", "result"]], left_index=True, right_index=True)
    
    # Map team names to match the FBRef 'opponent' format 
    map_values = {
        "Brighton and Hove Albion": "Brighton", 
        "Manchester United": "Manchester Utd", 
        "Newcastle United": "Newcastle Utd", 
        "Tottenham Hotspur": "Tottenham", 
        "West Ham United": "West Ham", 
        "Wolverhampton Wanderers": "Wolves"
    } 
    mapping = MissingDict(**map_values)
    
    combined_df["new_team"] = combined_df["team"].map(mapping)
    
    # Merge matches with themselves to find where Team A predictions agree with Team B predictions
    merged = combined_df.merge(combined_df, left_on=["date", "new_team"], right_on=["date", "opponent"])
    
    # Where Team A is predicted to win, and Team B is predicted to lose
    confident_predictions = merged[(merged["predicted_x"] == 1) & (merged["predicted_y"] == 0)]
    
    if len(confident_predictions) == 0:
        return 0, 0
        
    accuracy_counts = confident_predictions["actual_x"].value_counts()
    
    correct = accuracy_counts.get(1, 0)
    total = len(confident_predictions)
    
    cmv_precision = correct / total if total > 0 else 0
    return cmv_precision, total


if __name__ == "__main__":
    data_path = os.path.join(os.path.dirname(__file__), "..", "data", "matches.csv")
    
    print(f"Loading data from {data_path}...")
    try:
        matches = pd.read_csv(data_path)
    except FileNotFoundError:
        print("Matches data not found. Please run scraper.py first or ensure matches.csv is in the data/ folder.")
        exit(1)
        
    print("Preparing data and calculating rolling averages...")
    matches = prepare_data(matches)
    matches_rolling, roll_cols = engineer_rolling_features(matches)
    
    predictors = ["venue_code", "opp_code", "hour", "day_code"] + roll_cols
    
    print(f"Training Random Forest on {len(matches_rolling)} matches with {len(predictors)} features...")
    combined, acc, prec = make_predictions(matches_rolling, predictors)
    
    print("-" * 30)
    print(f"Baseline Accuracy: {acc:.2%}")
    print(f"Baseline Precision: {prec:.2%}")
    
    cmv_prec, conf_count = cross_match_validation(combined, matches_rolling)
    print(f"Cross-Match Validation Precision: {cmv_prec:.2%} (over {conf_count} confident matches)")
    print("-" * 30)
