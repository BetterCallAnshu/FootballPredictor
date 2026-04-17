import time
import requests
from bs4 import BeautifulSoup
import pandas as pd
import os

def scrape_team_data(standings_url: str):
    """
    Scrapes match and shooting data for Premier League teams from a given standings URL.
    Returns a pandas DataFrame of all combined team data.
    """
    print(f"Scraping standings from {standings_url}")
    data = requests.get(standings_url)
    
    soup = BeautifulSoup(data.text, 'lxml')
    # Use robust selector to find the stats table
    standings_table = soup.select('table.stats_table')
    if not standings_table:
        print("Could not find stats table.")
        return None
        
    links = standings_table[0].find_all('a')
    links = [l.get("href") for l in links if '/squads/' in l.get("href", "")]
    team_urls = [f"https://fbref.com{l}" for l in links]

    all_matches = []
    
    for team_url in team_urls:
        team_name = team_url.split("/")[-1].replace("-Stats", "").replace("-", " ")
        print(f"Scraping data for {team_name}...")
        
        # Give FBRef breathing room to prevent rate limits
        time.sleep(2)
        
        data = requests.get(team_url)
        try:
            matches = pd.read_html(data.text, match="Scores & Fixtures")[0]
        except ValueError:
            print(f"Scores & Fixtures not found for {team_name}")
            continue

        soup = BeautifulSoup(data.text, 'lxml')
        links = soup.find_all('a')
        shooting_links = [l.get("href") for l in links if l.get("href") and 'all_comps/shooting/' in l.get("href")]
        
        if not shooting_links:
            print(f"Shooting stats not found for {team_name}")
            continue
            
        # Give FBRef breathing room
        time.sleep(2)
        shooting_url = f"https://fbref.com{shooting_links[0]}"
        shooting_data = requests.get(shooting_url)
        
        try:
            shooting = pd.read_html(shooting_data.text, match="Shooting")[0]
        except ValueError:
            print(f"Shooting table not found for {team_name}")
            continue
            
        shooting.columns = shooting.columns.droplevel()
        
        try:
            team_data = matches.merge(shooting[["Date", "Sh", "SoT", "Dist", "FK", "PK", "PKatt"]], on="Date")
        except KeyError:
            print(f"Missing expected columns in shooting data for {team_name}")
            continue
            
        # Optional: You can extract the season from the standings URL if needed
        # team_data["season"] = ...
        team_data["team"] = team_name
        all_matches.append(team_data)

    if not all_matches:
        return None
        
    return pd.concat(all_matches, ignore_index=True)


if __name__ == "__main__":
    current_season_url = "https://fbref.com/en/comps/9/Premier-League-Stats"
    
    # Optional logic from the notebook to iterate backward through years:
    # previous_season_url = soup.select("a.prev")[0].get("href")
    
    print("Starting data scrape...")
    df = scrape_team_data(current_season_url)
    
    if df is not None:
        out_dir = os.path.join(os.path.dirname(__file__), "..", "data")
        os.makedirs(out_dir, exist_ok=True)
        out_path = os.path.join(out_dir, "matches.csv")
        
        df.to_csv(out_path, index=False)
        print(f"Data successfully scraped and saved to {out_path}.")
    else:
        print("Scraping failed.")
