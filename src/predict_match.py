import pandas as pd
import os
from sklearn.ensemble import RandomForestClassifier

def load_data(data_path):
    if not os.path.exists(data_path):
        print(f"Error: Could not find matches.csv at {data_path}.")
        return None
    return pd.read_csv(data_path)

def get_mappings(df):
    """
    Extracts the category mappings from the dataset to ensure
    the new prediction data is encoded identically to training data.
    """
    venue_mapping = {cat: code for code, cat in enumerate(df["venue"].astype("category").cat.categories)}
    opp_mapping = {cat: code for code, cat in enumerate(df["opponent"].astype("category").cat.categories)}
    return venue_mapping, opp_mapping

def calculate_current_form(df, team_name):
    """
    Finds the last 3 matches for a team and calculates their rolling averages.
    """
    team_data = df[df["team"] == team_name].sort_values("date")
    if len(team_data) < 3:
        return None
    
    # Get the last 3 matches
    last_3 = team_data.tail(3)
    
    # Calculate the mean of the relevant columns
    cols = ["gf", "ga", "sh", "sot", "dist", "fk", "pk", "pkatt"]
    
    # Return as a dictionary to easily build the new feature row
    rolling_features = {}
    for c in cols:
        rolling_features[f"{c}_rolling"] = last_3[c].mean()
        
    return rolling_features

def get_user_input(valid_teams, valid_opponents):
    """
    Interactively prompts the user for match details with validation.
    """
    print("\n--- Match Prediction System ---")
    
    # Prompt Team
    team = ""
    while team not in valid_teams:
        team = input("Enter Team name: ").strip()
        if team not in valid_teams:
            print(f"Invalid team. Please select an exact team name from the dataset (e.g. {list(valid_teams)[:3]})")
            
    # Prompt Opponent
    opponent = ""
    while opponent not in valid_opponents:
        opponent = input(f"Enter Opponent name for {team}: ").strip()
        if opponent not in valid_opponents:
            print(f"Invalid opponent. Please select an exact opponent name from the dataset.")
            
    # Prompt Venue
    venue = ""
    while venue not in ["Home", "Away"]:
        venue = input(f"Is {team} playing 'Home' or 'Away'? ").strip().capitalize()
        
    # Prompt Hour
    hour = -1
    while hour < 0 or hour > 23:
        try:
            hour = int(input("Enter match hour (0-23) (e.g., 15 for 3:00 PM): ").strip())
        except ValueError:
            pass
            
    # Prompt Day of Week
    day_code = -1
    days = {"Monday": 0, "Tuesday": 1, "Wednesday": 2, "Thursday": 3, "Friday": 4, "Saturday": 5, "Sunday": 6}
    while day_code == -1:
        day_input = input("Enter day of the week (e.g., Saturday): ").strip().capitalize()
        if day_input in days:
            day_code = days[day_input]
        else:
            print("Invalid day. Please enter a full day name like 'Saturday'.")
            
    return team, opponent, venue, hour, day_code

def main():
    data_path = os.path.join(os.path.dirname(__file__), "..", "data", "matches.csv")
    df = load_data(data_path)
    if df is None:
        exit(1)
        
    # Clean up standard cols identical to predictor.py
    df["date"] = pd.to_datetime(df["date"])
    
    # Establish valid inputs
    valid_teams = set(df["team"].unique())
    valid_opponents = set(df["opponent"].unique())
    
    venue_mapping, opp_mapping = get_mappings(df)
    
    # Get interactive input
    team, opponent, venue, hour, day_code = get_user_input(valid_teams, valid_opponents)
    
    # Get the team's current form (last 3 matches)
    form_features = calculate_current_form(df, team)
    if not form_features:
        print(f"\nError: Not enough historical data for {team} to calculate form. Need at least 3 previous matches.")
        exit(1)
        
    # Build prediction row
    pred_data = {
        "venue_code": venue_mapping[venue],
        "opp_code": opp_mapping[opponent],
        "hour": hour,
        "day_code": day_code
    }
    pred_data.update(form_features)
    
    predictors = ["venue_code", "opp_code", "hour", "day_code"] + list(form_features.keys())
    
    X_pred = pd.DataFrame([pred_data], columns=predictors)
    
    print("\nTraining Random Forest model on the full historical dataset...")
    
    # To train the model, we use the predictor.py logic, but train on ALL data
    # (Not just pre-2022, since we are predicting truly invisible future data)
    from predictor import prepare_data, engineer_rolling_features
    # We must reload data for training to use the shared logic cleanly
    df_train = pd.read_csv(data_path)
    df_train = prepare_data(df_train)
    df_train, _ = engineer_rolling_features(df_train)
    
    rf = RandomForestClassifier(n_estimators=50, min_samples_split=10, random_state=1)
    rf.fit(df_train[predictors], df_train["target"])
    
    # Predict
    print("\n--- Prediction Results ---")
    prediction = rf.predict(X_pred)[0]
    probabilities = rf.predict_proba(X_pred)[0]
    
    if prediction == 1:
        print(f"Prediction: {team} will WIN the match.")
        print(f"Confidence (Win Probability): {probabilities[1]:.1%}")
    else:
        print(f"Prediction: {team} will END IN A DRAW OR LOSS.")
        print(f"Confidence (Draw/Loss Probability): {probabilities[0]:.1%}")

if __name__ == "__main__":
    main()
