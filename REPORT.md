# Project Report: Premier League Prediction System

## 1. Introduction
The Premier League Football Predictor is a machine learning pipeline designed to predict the likelihood of a team winning a match. Instead of relying solely on baseline static features (such as Home/Away status and kick-off time), this system engineers dynamic, rolling-average features that encapsulate a "current form" representing how well a team has performed in their previous three outings.

## 2. Methodology

### 2.1. Data Collection (`scraper.py`)
Data is actively scraped from **FBref.com** utilizing `requests` and `BeautifulSoup`. 
The scraper isolates:
- Match Logs ("Scores & Fixtures"): Result, Home/Away, Opponent, Time.
- Shooting Statistics: Shot counts, Shots on Target, Free Kicks, Penalty Kicks.

The datasets are merged on the `Date` column, resulting in a robust, multi-dimensional feature set stored in `matches.csv`.

### 2.2. Feature Engineering (`predictor.py`)
Predicting sports outcomes is notoriously difficult due to variance. To combat this, several techniques were employed:
1. **Categorical Encoding:** `venue` (Home/Away), `opponent`, and day of the week are transformed into numerical codes for the model.
2. **Time Parsing:** The specific string representations of kickoff time are simplified to numerical hours, helping the model identify potential time-of-day behavioral correlations.
3. **Dynamic Form Calculation:** By grouping by team and applying a rolling average of a 3-match window on essential fields (goals for, goals against, shots, shots on target), the system provides the model with short-term momentum data, which often holds higher predictive power than long-term season averages.

### 2.3. Model Strategy
A **Random Forest Classifier** (`RandomForestClassifier` from `scikit-learn`) is used.
- **Why Random Forest?** Random Forests consist of ensembles of decision trees, reducing the risk of overfitting (common in varied datasets like football outcomes) and easily interpreting non-linear relationships (e.g., the combination of being at home *while* having high shots-on-target).
- **Hyperparameters:** The model is relatively lightweight (50 estimators, minimum samples split of 10) to heavily penalize overconfidence in an intrinsically random domain. 

### 2.4. Validation Technique
To ensure validity, `predictor.py` utilizes **Time-Series Splitting**.
- Training Set: Matches prior to 2022.
- Testing Set: Matches 2022 and onwards.
This represents real-world prediction accuracy, as future data is strictly isolated.

Additionally, a custom **Cross-Match Validation** metric is used. Since every match contains two teams, the system validates the prediction by checking for consensus. If the model confidently predicts Team A will Win, and *also* predicts Team B will Lose, this consensus prediction is isolated and evaluated, often yielding higher precision rates.

## 3. The Live Prediction Interface
The `predict_match.py` script serves as the user-facing deployment mechanism. It forces standardizing the input data with the exact category codes generated in the training set and constructs the "current form" in real-time. Because the goal of this script is predictive inference rather than evaluation, the Random Forest model is retrained on the complete dataset (including post-2022 test values) to benefit from the maximum possible context window.

## 4. Conclusion & Future Refinements
The model successfully synthesizes momentum using 3-game rolling averages applied to a Random Forest classifier. 
Potential avenues for future refinement include:
1. **Injury Status / Lineups:** Scraping expected goals (xG) statistics and player data to gauge squad strength variation.
2. **Different Window Sizes:** Tuning the rolling average size (e.g., last 5 games vs. last 3 games).
3. **Advanced Models:** Substituting Random Forest with Gradient Boosted architectures like XGBoost or LightGBM for improved edge-case accuracy.
