"""
backfill_ratings_franchise.py

Fills in missing imdb_rating and franchise_indicator values in a CSV.
Use after collect_metadata_v2.py for data collected after OMDb API usage limit reached or franchise indicator not included
Only makes a request for rows where value is null.
 
Requires env vars: OMDB_API_KEY (for imdb_rating), TMDB_API_KEY (for franchise_indicator)
"""

import os
import time
import pandas as pd
import requests

INPUT_FILE = "backfill_input.csv"
OMDB_DELAY = 1.0
TMDB_DELAY = 0.27
# omdb key (alison): 1dffeb86

df = pd.read_csv(INPUT_FILE)

missing_rating = df[df["imdb_rating"].isna()]
missing_franchise = df[df["franchise_indicator"].isna()]

print(f"There are {len(df)} total rows")
print(f"{len(missing_rating)} rows missing imdb_rating")
print(f"{len(missing_franchise)} rows missing franchise_indicator")

def fetch_rating(title):
    if not title:
        return None
    try:
        r = requests.get(
            "http://www.omdbapi.com",
            params={"apikey": os.environ["OMDB_API_KEY"], "t": title},
            timeout=10
        )
        data = r.json()
        if data.get("Response") != "True":
            return None
        raw = data.get("imdbRating", "N/A")
        return float(raw) if raw not in ("N/A", "", None) else None
    except Exception:
        return None

print("\nBackfilling imdb_rating...")
for i, (idx, row) in enumerate(missing_rating.iterrows()):
    title = str(row.get("title", "") or "")
    print(f"[{i+1}/{len(missing_rating)}] {title}", end=" ... ")
 
    rating = fetch_rating(title)
    if rating:
        df.at[idx, "imdb_rating"] = rating
        print(rating)
    else:
        print("not found")
 
    time.sleep(OMDB_DELAY)


# Franchise indicator with TMDb (search by title, then details)
 
def fetch_franchise(title):
    if not title:
        return None
    try:
        # 1- search for movie to get TMDb ID
        search = requests.get(
            "https://api.themoviedb.org/3/search/movie",
            params={"api_key": os.environ["TMDB_API_KEY"], "query": title},
            timeout=15
        )
        results = search.json().get("results", [])
        if not results:
            return None
        tmdb_id = results[0]["id"]
        time.sleep(TMDB_DELAY)
 
        # 2- fetch details to check belongs_to_collection
        detail = requests.get(
            f"https://api.themoviedb.org/3/movie/{tmdb_id}",
            params={"api_key": os.environ["TMDB_API_KEY"]},
            timeout=15
        )
        collection = detail.json().get("belongs_to_collection")
        return 1 if collection else 0
    except Exception:
        return None

print("\nBackfilling franchise_indicator...")
for i, (idx, row) in enumerate(missing_franchise.iterrows()):
    title = str(row.get("title", "") or "")
    print(f"[{i+1}/{len(missing_franchise)}] {title}", end=" ... ")
 
    flag = fetch_franchise(title)
    if flag is not None:
        df.at[idx, "franchise_indicator"] = flag
        print(flag)
    else:
        print("not found")
 
    time.sleep(TMDB_DELAY)

df.to_csv(INPUT_FILE, index=False)
print(f"\nDone")
print(f"  imdb_rating filled: {df['imdb_rating'].notna().sum()} / {len(df)}")
print(f"  franchise_indicator filled: {df['franchise_indicator'].notna().sum()} / {len(df)}")