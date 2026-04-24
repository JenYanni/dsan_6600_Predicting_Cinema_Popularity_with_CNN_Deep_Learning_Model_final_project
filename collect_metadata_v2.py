"""
collect_metadata_v2.py (FINAL)

Collects US theatrical movie releases between START_DATE and END_DATE

Writes output CSV with columns tmdb_id, imdb_id, title, release_year, 
release_date, genres, imdb_rating, opening_weekend_domestic, trailer_url

Only keeps rows with a trailer URL *AND* an opening weekend gross

Define env vars:
    TMDB_API_KEY
    OMDB_API_KEY
"""

import json
import logging
import os
import re
import time

import pandas as pd
import requests
from bs4 import BeautifulSoup

# Settings
START_DATE = "2021-10-30"
END_DATE = "2021-12-31"
OUTPUT_FILE = "movies_10-2021_to_12-2021.csv"
MIN_VOTES = 10 # skip movies w/ <5 or <10 TMDb votes

# secs between requests
TMDB_DELAY = 0.27
OMDB_DELAY = 0.5
BOM_DELAY = 2.5

# url bases
TMDB_BASE = "https://api.themoviedb.org/3"
OMDB_BASE = "http://www.omdbapi.com"
BOM_BASE = "https://www.boxofficemojo.com/title"

BOM_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "en-US,en;q=0.9",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
}

# Logging for tracking
logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger(__name__)

# TMDb

def tmdb_get(path, params):
    params = {**params, "api_key": os.environ["TMDB_API_KEY"]}
    for _ in range(3):
        r = requests.get(f"{TMDB_BASE}{path}", params=params, timeout=15)
        if r.status_code == 429: # exceeded rate limit
            time.sleep(5)
            continue
        if r.status_code == 404: # not found
            return None
        r.raise_for_status()
        return r.json()
    return None

def get_genre_map():
    data = tmdb_get("/genre/movie/list", {"language": "en-US"})
    return {g["id"]: g["name"] for g in data["genres"]}

def discover_page(page):
    return tmdb_get("/discover/movie", {
        "with_release_type": "3", # theatrical only
        "primary_release_date.gte": START_DATE,
        "primary_release_date.lte": END_DATE,
        "sort_by": "primary_release_date.asc",
        "page": page,
        "language": "en-US",
        "region": "US",
        "include_adult": "false"
    })

def get_details(tmdb_id):
    return tmdb_get(f"/movie/{tmdb_id}", {"append_to_response": "videos", "language": "en-US"})

def pick_trailer(videos):
    clips = (videos or {}).get("results", [])
    yt = [v for v in clips if v.get("site") == "YouTube"]
    if not yt:
        return None
    yt.sort(key=lambda v: (
        0 if v.get("official") else 1,
        {"Trailer": 0, "Teaser": 1, "Clip": 2, "Featurette": 3}.get(v.get("type", ""), 9)
    ))
    return f"https://www.youtube.com/watch?v={yt[0]['key']}"


# ---------
# OMDb

def get_imdb_rating(imdb_id):
    key = os.environ.get("OMDB_API_KEY", "")
    if not key or not imdb_id:
        return None
    try:
        r = requests.get(OMDB_BASE, params={"apikey": key, "i": imdb_id}, timeout=10)
        data = r.json()
        if data.get("Response") != "True":
            return None
        raw = data.get("imdbRating", "N/A")
        return float(raw) if raw not in ("N/A", "", None) else None
    except Exception:
        return None

# ---------
# Box Office Mojo (opening weekend)

def _parse_dollars(text):
    cleaned = re.sub(r"[^\d]", "", str(text))
    return int(cleaned) if cleaned else None

def get_opening_weekend(imdb_id):
    if not imdb_id or not imdb_id.startswith("tt"):
        return None

    r = requests.get(f"{BOM_BASE}/{imdb_id}/", headers=BOM_HEADERS, timeout=20)
    if r.status_code in (403, 404):
        return None
    if r.status_code == 429:
        time.sleep(60)
        r = requests.get(f"{BOM_BASE}/{imdb_id}/", headers=BOM_HEADERS, timeout=20)
    r.raise_for_status()

    soup = BeautifulSoup(r.text, "html.parser")

    # Strategy 1: parse __NEXT_DATA__ JSON blob
    tag = soup.find("script", {"id": "__NEXT_DATA__"})
    if tag and tag.string:
        data = json.loads(tag.string)

        def walk(obj, depth=0):
            if depth > 25:
                return None
            if isinstance(obj, dict):
                for key in ("openingWeekendGross", "openingWeekend", "openingGross"):
                    if key in obj:
                        val = obj[key]
                        if isinstance(val, (int, float)) and val > 0:
                            return int(val)
                        if isinstance(val, dict):
                            for subkey in ("amount", "total", "gross"):
                                sub = val.get(subkey)
                                if isinstance(sub, (int, float)) and sub > 0:
                                    return int(sub)
                                if isinstance(sub, dict):
                                    amt = sub.get("amount") or sub.get("total")
                                    if isinstance(amt, (int, float)) and amt > 0:
                                        return int(amt)
                for v in obj.values():
                    result = walk(v, depth + 1)
                    if result:
                        return result
            elif isinstance(obj, list):
                for item in obj:
                    result = walk(item, depth + 1)
                    if result:
                        return result
            return None

        result = walk(data)
        if result:
            return result

    # Strategy 2: scan text for "Domestic Opening" near dollar amt
    for el in soup.find_all(string=re.compile(r"Domestic\s+Opening", re.I)):
        parent = el.find_parent()
        for _ in range(5):
            if parent is None:
                break
            match = re.search(r"\$([\d,]+)", parent.get_text(" ", strip=True))
            if match:
                val = _parse_dollars(match.group(1))
                if val and val > 1000:
                    return val
            parent = parent.find_parent()

    return None

# ---------
# Main

if not os.environ.get("TMDB_API_KEY"):
    raise SystemExit("ERROR: TMDB_API_KEY environment variable not set")
if not os.environ.get("OMDB_API_KEY"):
    log.warning("OMDB_API_KEY not set. IMDb ratings will be null")

genre_map = get_genre_map()
first_page = discover_page(1)
total_pages = min(first_page["total_pages"], 500) # TMDb page limit
log.info(f"TMDb: {first_page['total_results']} movies across {total_pages} pages")

rows = []

for page in range(1, total_pages + 1):
    log.info(f"Page {page}/{total_pages}  ({len(rows)} collected so far)")
    page_data = first_page if page == 1 else discover_page(page)
    time.sleep(TMDB_DELAY)
    if not page_data:
        continue

    for stub in page_data.get("results", []):
        if stub.get("vote_count", 0) < MIN_VOTES:
            continue

        details = get_details(stub["id"])
        time.sleep(TMDB_DELAY)
        if not details:
            continue

        imdb_id = details.get("imdb_id") or ""

        trailer_url = pick_trailer(details.get("videos"))
        if not trailer_url:
            continue

        genre_list = [genre_map.get(g["id"], "") for g in details.get("genres", [])]
        genre1, genre2 = (genre_list + [None, None])[:2]

        # (NEW) Franchise
        collection = details.get("belongs_to_collection")
        franchise_flag = 1 if collection else 0

        log.info(f"  {details.get('title')} ({imdb_id}) — fetching BOM...")
        opening_weekend = get_opening_weekend(imdb_id)
        time.sleep(BOM_DELAY)

        if not opening_weekend:
            log.info("    -> no opening weekend data, skipping")
            continue

        log.info(f"    -> ${opening_weekend:,}")

        imdb_rating = get_imdb_rating(imdb_id)
        time.sleep(OMDB_DELAY)

        rows.append({
            "tmdb_id": stub["id"],
            "imdb_id": imdb_id,
            "title": details.get("title", ""),
            "release_year": (details.get("release_date") or "")[:4],
            "release_date": details.get("release_date", ""),
            "genre1": genre1,
            "genre2": genre2,
            "major_franchise": franchise_flag,
            "imdb_rating": imdb_rating,
            "opening_weekend_domestic": opening_weekend,
            "trailer_url": trailer_url,
        })

df = pd.DataFrame(rows)
df.to_csv(OUTPUT_FILE, index=False)
log.info(f"Done, {len(df)} movies written to {OUTPUT_FILE}")