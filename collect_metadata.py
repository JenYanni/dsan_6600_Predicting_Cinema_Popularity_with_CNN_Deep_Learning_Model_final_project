"""
collect_metadata.py
-------------------
FilmNet Data Pipeline — Step 1

Pulls movie metadata for all US theatrical releases between May 2021–Sep 2023.
Writes results to movies.csv, checkpointing progress so the run is resumable.

Data sources:
  - TMDb API -> title, release date, genres, franchise, budget, total revenue, trailer URL
  - OMDb API -> IMDb rating (cross-referenced via IMDb ID from TMDb)


Flags:
  --output PATH        CSV output path, default is movies.csv
  --min-votes N        Skip movies with fewer than N TMDb votes (default: 10)
  --english-only       Only include en/es/fr/de/ja/ko/zh original-language films
  --resume             Force resume from checkpoint, default is auto-detected
"""

import argparse
import json
import logging
import os
import re
import time
from pathlib import Path

import pandas as pd
import requests
from bs4 import BeautifulSoup

# Config

TMDB_BASE = "https://api.themoviedb.org/3"
OMDB_BASE = "http://www.omdbapi.com"

# START_DATE = "2021-05-01"
# END_DATE = "2023-09-30"
START_DATE = "2014-01-01"
END_DATE = "2015-12-31"

# Rate-limit delays (seconds)
TMDB_DELAY = 0.27 # ~37 req/10s, safely under 40 limit
OMDB_DELAY = 0.5 # conservative for free tier (1000 req/day = ~1/86s)
RETRY_WAIT = 5.0 # wait on 429/503

SCRAPER_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "en-US,en;q=0.9",
}

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

# API helper functions

def tmdb_get(path: str, params: dict, retries: int = 3) -> dict | None:
    """GET from TMDb w/ retry on rate-limit"""
    params["api_key"] = os.environ["TMDB_API_KEY"]
    for attempt in range(retries):
        try:
            r = requests.get(f"{TMDB_BASE}{path}", params=params, timeout=15)
            if r.status_code == 429:
                log.warning("TMDb rate limited — waiting...")
                time.sleep(RETRY_WAIT)
                continue
            if r.status_code == 404:
                return None
            r.raise_for_status()
            return r.json()
        except requests.RequestException as e:
            log.warning(f"TMDb request failed ({attempt+1}/{retries}): {e}")
            time.sleep(RETRY_WAIT)
    return None

def omdb_get(imdb_id: str) -> dict | None:
    """Fetch OMDb record by IMDb ID"""
    key = os.environ.get("OMDB_API_KEY", "")
    if not key or not imdb_id:
        return None
    try:
        r = requests.get(OMDB_BASE, params={"apikey": key, "i": imdb_id}, timeout=10)
        r.raise_for_status()
        data = r.json()
        return data if data.get("Response") == "True" else None
    except Exception as e:
        log.debug(f"OMDb failed for {imdb_id}: {e}")
        return None

def get_genre_map() -> dict[int, str]:
    data = tmdb_get("/genre/movie/list", {"language": "en-US"})
    if data:
        return {g["id"]: g["name"] for g in data["genres"]}
    raise RuntimeError("Could not fetch TMDb genre list")


# TMDb discover + details

def discover_page(page: int) -> dict | None:
    return tmdb_get("/discover/movie", {
        "with_release_type": "3", # theatrical
        "primary_release_date.gte": START_DATE,
        "primary_release_date.lte": END_DATE,
        "sort_by": "primary_release_date.asc",
        "page": page,
        "language": "en-US",
        "region": "US",
        "include_adult": "false",
    })

def get_details(tmdb_id: int) -> dict | None:
    """Fetch full movie details: videos, release_dates, credits"""
    return tmdb_get(
        f"/movie/{tmdb_id}",
        {"append_to_response": "videos,release_dates,credits", "language": "en-US"},
    )

def pick_trailer(videos: dict) -> str | None:
    """
    Return best YouTube trailer URL from TMDb video results
    Priority: Official Trailer > Trailer > Teaser > Clip/Featurette > any YouTube
    Within each type, prefer official flag = True and pick most recent
    """
    clips = videos.get("results", []) if videos else []
    yt = [v for v in clips if v.get("site") == "YouTube"]
    if not yt:
        return None

    def sort_key(v):
        type_order = {"Trailer": 0, "Teaser": 1, "Clip": 2, "Featurette": 3}
        official = 0 if v.get("official") else 1
        return (official, type_order.get(v.get("type", ""), 9), v.get("name", ""))

    yt.sort(key=sort_key)
    return f"https://www.youtube.com/watch?v={yt[0]['key']}"


# New helper, extracts director and top 5 billed actors from TMDb credits block
# TMDb returns cast in billing order (order=0 is top-billed), slice [:5] for leads
def extract_credits(credits: dict) -> tuple[str, str]:
    """
    Parses TMDb credits block into (director, top_cast)
    Returns primary director name (or first listed if co-directors), + top five actors in billing order
    """
    if not credits:
        return "", ""
 
    # Director - from crew, job == "Director"
    directors = [
        p["name"] for p in credits.get("crew", [])
        if p.get("job") == "Director"
    ]
    director = directors[0] if directors else ""
 
    # Top 5 billed cast -- cast list already sorted by billing order
    cast = credits.get("cast", [])
    top_cast = "|".join(p["name"] for p in cast[:5])
 
    return director, top_cast


# Checkpoint helpers

CHECKPOINT_FILE = "checkpoint.json"

def load_checkpoint() -> dict:
    if Path(CHECKPOINT_FILE).exists():
        with open(CHECKPOINT_FILE) as f:
            return json.load(f)
    return {"processed_tmdb_ids": [], "last_completed_page": 0}

def save_checkpoint(processed_ids: set, last_page: int):
    with open(CHECKPOINT_FILE, "w") as f:
        json.dump({
            "processed_tmdb_ids": list(processed_ids),
            "last_completed_page": last_page,
        }, f)


# ---------------------------------------------------------------------------
# Main

def main():
    parser = argparse.ArgumentParser(description="FilmNet metadata collector")
    parser.add_argument("--output",       default="movies.csv")
    parser.add_argument("--min-votes",    type=int, default=10,
                        help="Skip movies with fewer than N TMDb votes")
    parser.add_argument("--english-only", action="store_true",
                        help="Filter to major-language releases only")
    parser.add_argument("--resume",       action="store_true")
    args = parser.parse_args()

    # Validate keys
    if not os.environ.get("TMDB_API_KEY"):
        raise SystemExit("ERROR: TMDB_API_KEY environment variable not set.")
    if not os.environ.get("OMDB_API_KEY"):
        log.warning("OMDB_API_KEY not set — IMDb ratings will be skipped.")

    log.info("Fetching TMDb genre list...")
    genre_map = get_genre_map()

    # Load checkpoint / existing CSV
    checkpoint = load_checkpoint()
    processed_ids: set = set(checkpoint["processed_tmdb_ids"])
    start_page = checkpoint["last_completed_page"] + 1 if args.resume or checkpoint["last_completed_page"] > 0 else 1

    rows: list[dict] = []
    if Path(args.output).exists() and (args.resume or start_page > 1):
        rows = pd.read_csv(args.output).to_dict("records")
        log.info(f"Resuming — loaded {len(rows)} existing rows from {args.output}")

    # Probe total pages
    first = discover_page(1)
    if not first:
        raise SystemExit("Could not reach TMDb discover endpoint. Check API key")
    total_pages = min(first["total_pages"], 500)  # TMDb hard cap
    total_results = first["total_results"]
    log.info(f"TMDb reports {total_results} theatrical releases — {total_pages} pages to process.")

    for page in range(start_page, total_pages + 1):
        log.info(f"--- Page {page}/{total_pages}  ({len(rows)} movies collected so far) ---")

        page_data = discover_page(page) if page > 1 else first
        time.sleep(TMDB_DELAY)
        if not page_data:
            log.warning(f"Page {page} returned nothing — skipping")
            continue

        for stub in page_data.get("results", []):
            tmdb_id = stub["id"]

            if tmdb_id in processed_ids:
                continue

            # Cheap pre-filter: skip low-engagement titles
            if stub.get("vote_count", 0) < args.min_votes:
                processed_ids.add(tmdb_id)
                continue

            # --- TMDb detail fetch ---
            details = get_details(tmdb_id)
            time.sleep(TMDB_DELAY)
            if not details:
                processed_ids.add(tmdb_id)
                continue

            imdb_id = details.get("imdb_id") or ""

            # --- Trailer URL (skip movies with no trailer at all) ---
            trailer_url = pick_trailer(details.get("videos"))
            if not trailer_url:
                log.debug(f"No trailer found for {details.get('title')} — skipping")
                processed_ids.add(tmdb_id)
                continue

            # Language filter
            if args.english_only and details.get("original_language") not in (
                "en", "es", "fr", "de", "ja", "ko", "zh"
            ):
                processed_ids.add(tmdb_id)
                continue

            # --- Genres ---
            genres = [genre_map.get(g["id"], "") for g in details.get("genres", [])]

            # --- Franchise ---
            collection = details.get("belongs_to_collection")
            franchise_flag = 1 if collection else 0
            franchise_name = collection.get("name", "") if collection else ""

            # --- OMDb: IMDb rating ---
            imdb_rating = None
            omdb_data = omdb_get(imdb_id)
            if omdb_data:
                raw = omdb_data.get("imdbRating", "N/A")
                imdb_rating = float(raw) if raw not in ("N/A", "", None) else None
            time.sleep(OMDB_DELAY)

            director, top_cast = extract_credits(details.get("credits", {}))

            # --- Assemble row ---
            row = {
                # Identifiers
                "tmdb_id":                tmdb_id,
                "imdb_id":                imdb_id,

                # Core fields
                "title":                  details.get("title", ""),
                "release_year":           (details.get("release_date") or "")[:4],
                "release_date":           details.get("release_date", ""),
                "genres":                 "|".join(genres),
                "director":               director,
                "top_cast":               top_cast, 

                # Franchise
                "major_franchise":        franchise_flag, # 0 or 1
                "franchise_name":         franchise_name,

                # Ratings & engagement
                "imdb_rating":            imdb_rating,
                # "tmdb_vote_average":      details.get("vote_average"),
                # "tmdb_vote_count":        details.get("vote_count"),
                # "popularity":             details.get("popularity"),

                # Box office
                "opening_weekend_domestic": None,
                "box_class":              None,
                "budget":                 details.get("budget") or None,

                # Trailer
                "trailer_url":            trailer_url,
                "trailer_length_sec":     None,  # to be populated by download_trailers.py

                # Other metadata
                # "runtime_min":            details.get("runtime"),
                "original_language":      details.get("original_language"),
                "tagline":                details.get("tagline", ""),
                "overview":               (details.get("overview") or "")[:500],
            }

            rows.append(row)
            processed_ids.add(tmdb_id)

        # Checkpoint after every page
        pd.DataFrame(rows).to_csv(args.output, index=False)
        save_checkpoint(processed_ids, page)

    # Final save
    df = pd.DataFrame(rows)
    df.to_csv(args.output, index=False)

    # Summary
    log.info("=" * 60)
    log.info(f"DONE. {len(df)} movies written to {args.output}")
    log.info(f"  With trailer URL:          {df['trailer_url'].notna().sum()}")
    log.info(f"  With IMDb rating:          {df['imdb_rating'].notna().sum()}")
    log.info(f"  With budget:               {df['budget'].notna().sum()}")
    log.info(f"  With director:             {(df['director'] != '').sum()}")
    log.info(f"  With cast:                 {(df['top_cast'] != '').sum()}")
    log.info(f"  Franchise (flag=1):        {(df['major_franchise'] == 1).sum()}")
    log.info(f"  opening_weekend_domestic:  run enrich_revenue.py to populate")
    log.info("=" * 60)


if __name__ == "__main__":
    main()
