# Walkthrough: Premier League Football Predictor

This guide will walk you through setting up and using the Football Predictor system step by step.

## Step 1: Install Dependencies
First, ensure you are in the project folder and install the required Python libraries.
```bash
cd "C:\Users\Anshuman Yadav\Desktop\Football_Predictor"
pip install -r requirements.txt
```
This installs `requests`, `beautifulsoup4`, `lxml` (for web scraping), along with `pandas` and `scikit-learn` (for data processing and machine learning).

## Step 2: Fetching the Data
The prediction model relies on up-to-date football statistics. We obtain this dataset using the scraper.
```bash
python src/scraper.py
```
**What happens behind the scenes?**
- The script connects to `fbref.com`'s Premier League stats page.
- It finds the URLs for all competing teams.
- For each team, it downloads their entire match history ("Scores & Fixtures").
- It then downloads their "Shooting" statistics.
- Finally, it merges the data on the match date, cleans it, and dumps everything into `data/matches.csv`. 

*(Note: There are delays built into the script using `time.sleep()` to avoid rate-limiting from the website, so it may take a minute or two to complete.)*

## Step 3: Validating the Model
Before we trust the model with future predictions, it's a good idea to check its historical performance.
```bash
python src/predictor.py
```
**What happens behind the scenes?**
- The script loads `data/matches.csv` and engineers categorical variables out of string text (Venue, Opponent, etc.).
- It generates rolling-average features: it takes an average of the last 3 games for stats like goals scored (`gf`), goals against (`ga`), shots (`sh`), and shots on target (`sot`).
- A `RandomForestClassifier` is trained on matches taking place before 2022 and tested on matches after 2022.
- The script prints the Baseline Accuracy, Precision, and a special "Cross-Match Validation Precision" derived by seeing if the model's prediction for Team A (Win) aligns with its prediction for Team B (Loss).

## Step 4: Making Live Predictions
Now you're ready to predict an actual, upcoming match.
```bash
python src/predict_match.py
```
When you run this script, it will interactively prompt you for match information:
1. **Team Name:** (e.g., `Liverpool`)
2. **Opponent Name:** (e.g., `Manchester City`)
3. **Venue:** (`Home` or `Away`)
4. **Hour:** (The kick-off hour, e.g. `20` for 8:00 PM)
5. **Day:** (e.g. `Monday`)

**What happens behind the scenes?**
- The script searches `matches.csv` to find the exact historical performance of the Team over their last 3 games and calculates their "Current Form".
- It retrains the `RandomForestClassifier` on the **entire** historical dataset (to maximize model knowledge) using these calculated features.
- It returns whether the team is predicted to Win, or get a Draw/Loss, along with a percentage-based confidence level.
