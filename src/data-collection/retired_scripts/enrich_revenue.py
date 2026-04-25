"""
enrich_revenue.py
-----------------
FilmNet Data Pipeline — Step 1b (run after collect_metadata.py)

Backfills two columns in movies.csv that collect_metadata.py leaves blank:
  - opening_weekend_domestic  (scraped from IMDb box office section)
  - box_class                 (derived label: low / medium / high / blockbuster)

Box class thresholds:
  low         < $15,000,000
  medium      $15,000,000 - $49,999,999
  high        $50,000,000 - $99,999,999
  blockbuster >= $100,000,000

Usage:
  python enrich_revenue.py
  python enrich_revenue.py --csv movies.csv --delay 3.0 --limit 50

  --csv PATH     CSV to update in-place (default: movies.csv)
  --delay N      Seconds between IMDb requests (default: 2.5)
  --limit N      Stop after N requests (useful for testing)
  --overwrite    Re-fetch even rows that already have opening_weekend_domestic
"""

import argparse
import json
import logging
import re
import time
from pathlib import Path

import pandas as pd
import requests
from bs4 import BeautifulSoup

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

IMDB_BASE = "https://www.imdb.com/title"

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept-Language":  "en-US,en;q=0.9",
    "Accept":           "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Encoding":  "gzip, deflate, br",
    "Connection":       "keep-alive",
}

# Box class thresholds (in dollars)
BOX_CLASS_BINS   = [0, 15_000_000, 50_000_000, 100_000_000, float("inf")]
BOX_CLASS_LABELS = ["low", "medium", "high", "blockbuster"]


# ---------------------------------------------------------------------------
# IMDb scraper
# ---------------------------------------------------------------------------

def _parse_money(text: str) -> int | None:
    """Convert '$12,345,678' or '12345678' to integer, or None if unparseable."""
    cleaned = re.sub(r"[^\d]", "", str(text))
    return int(cleaned) if cleaned else None

def _extract_from_next_data(soup: BeautifulSoup) -> int | None:
    """
    Primary strategy: parse IMDb's __NEXT_DATA__ JSON blob.

    IMDb embeds all page data in a <script id="__NEXT_DATA__"> tag.
    The opening weekend gross lives at different paths depending on the page
    version, so search recursively for keys containing 'openingWeekend'
    or 'gross' near 'domestic' context.
    """
    tag = soup.find("script", {"id": "__NEXT_DATA__"})
    if not tag or not tag.string:
        return None

    try:
        data = json.loads(tag.string)
    except json.JSONDecodeError:
        return None

    # Recursively walk the JSON looking for opening weekend gross
    def walk(obj, depth=0):
        if depth > 20:   # safety limit
            return None
        if isinstance(obj, dict):
            # IMDb v1 structure: boxOffice.openingWeekendGross.gross.amount
            if "openingWeekendGross" in obj:
                owg = obj["openingWeekendGross"]
                # May be nested as owg.gross.amount or owg.amount
                if isinstance(owg, dict):
                    gross = owg.get("gross") or owg
                    if isinstance(gross, dict):
                        amount = gross.get("amount") or gross.get("total")
                        if amount:
                            return _parse_money(amount)

            # IMDb v2 structure: edges/node pattern with grossAmount
            for k, v in obj.items():
                if isinstance(k, str) and "openingweekend" in k.lower():
                    result = walk(v, depth + 1)
                    if result:
                        return result
                else:
                    result = walk(v, depth + 1)
                    if result:
                        return result

        elif isinstance(obj, list):
            for item in obj:
                result = walk(item, depth + 1)
                if result:
                    return result
        return None

    return walk(data)


def _extract_from_html(soup: BeautifulSoup) -> int | None:
    """
    Fallback strategy: parse the visible box office section of the IMDb page.

    IMDb's box office section has a list of label/value pairs.
    We look for a list item whose label contains 'Opening Weekend' and
    whose value contains a dollar amount.
    """
    # Strategy A: structured list items with data-testid attributes
    for item in soup.find_all("li", attrs={"data-testid": True}):
        label_el = item.find("span", class_=re.compile(r"label|ipc-metadata-list-item__label", re.I))
        value_el = item.find("span", class_=re.compile(r"value|ipc-metadata-list-item__content", re.I))
        if label_el and value_el:
            if "opening" in label_el.get_text().lower():
                money = re.search(r"\$([\d,]+)", value_el.get_text())
                if money:
                    return _parse_money(money.group(0))

    # Strategy B: any visible text pattern near "Opening Weekend"
    for el in soup.find_all(string=re.compile(r"Opening Weekend", re.I)):
        container = el.find_parent()
        for _ in range(4):   # walk up a few levels
            if container is None:
                break
            text = container.get_text(" ", strip=True)
            money = re.search(r"\$([\d,]+)", text)
            if money:
                return _parse_money(money.group(0))
            container = container.find_parent()

    # Strategy C: regex over full page text (last resort)
    full_text = soup.get_text(" ", strip=True)
    match = re.search(
        r"Opening\s+Weekend(?:\s+\(US[^)]*\))?\s+\$([\d,]+)", full_text, re.I
    )
    if match:
        return _parse_money(match.group(1))

    return None


def fetch_opening_weekend(imdb_id: str) -> int | None:
    """
    Fetch domestic opening weekend gross for a movie from its IMDb page.

    Tries __NEXT_DATA__ JSON first (most reliable), then falls back to
    HTML parsing. Returns the gross as an integer (dollars), or None.
    """
    if not imdb_id or not str(imdb_id).startswith("tt"):
        return None

    url = f"{IMDB_BASE}/{imdb_id}/"
    try:
        r = requests.get(url, headers=HEADERS, timeout=20)
        if r.status_code == 404:
            log.debug(f"IMDb 404 for {imdb_id}")
            return None
        if r.status_code == 403:
            log.warning(f"IMDb 403 (bot block) for {imdb_id} — try increasing --delay")
            return None
        if r.status_code == 429:
            log.warning("IMDb rate-limited — waiting 60s")
            time.sleep(60)
            r = requests.get(url, headers=HEADERS, timeout=20)
        r.raise_for_status()
    except requests.RequestException as e:
        log.debug(f"IMDb request failed for {imdb_id}: {e}")
        return None

    soup = BeautifulSoup(r.text, "html.parser")

    # Try JSON blob first
    result = _extract_from_next_data(soup)
    if result:
        log.debug(f"  [{imdb_id}] Found via __NEXT_DATA__: ${result:,}")
        return result

    # Fall back to HTML parsing
    result = _extract_from_html(soup)
    if result:
        log.debug(f"  [{imdb_id}] Found via HTML parse: ${result:,}")
        return result

    return None


# ---------------------------------------------------------------------------
# Box class assignment
# ---------------------------------------------------------------------------

def assign_box_class(revenue: float | int | None) -> str | None:
    """
    Assign a box office class label based on opening weekend domestic gross.

    Thresholds:
      low         < $15M
      medium      $15M – $49.99M
      high        $50M – $99.99M
      blockbuster >= $100M

    Returns None for missing/zero revenue.
    """
    if revenue is None or revenue != revenue:   # NaN check
        return None
    revenue = float(revenue)
    if revenue <= 0:
        return None
    if revenue < 15_000_000:
        return "low"
    elif revenue < 50_000_000:
        return "medium"
    elif revenue < 100_000_000:
        return "high"
    else:
        return "blockbuster"


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="FilmNet revenue enricher")
    parser.add_argument("--csv",       default="movies.csv")
    parser.add_argument("--delay",     type=float, default=2.5,
                        help="Seconds between IMDb requests (default: 2.5)")
    parser.add_argument("--limit",     type=int, default=None,
                        help="Stop after N IMDb fetches (for testing)")
    parser.add_argument("--overwrite", action="store_true",
                        help="Re-fetch rows that already have opening_weekend_domestic")
    args = parser.parse_args()

    if not Path(args.csv).exists():
        raise SystemExit(f"CSV not found: {args.csv}. Run collect_metadata.py first.")

    df = pd.read_csv(args.csv)

    # Ensure columns exist (in case CSV was made before this script was added)
    if "opening_weekend_domestic" not in df.columns:
        df["opening_weekend_domestic"] = None
    if "box_class" not in df.columns:
        df["box_class"] = None

    # Decide which rows need fetching
    if args.overwrite:
        needs_fetch = df[df["imdb_id"].notna()].index.tolist()
    else:
        needs_fetch = df[
            df["imdb_id"].notna() &
            df["opening_weekend_domestic"].isna()
        ].index.tolist()

    log.info(f"Loaded {len(df)} movies from {args.csv}")
    log.info(f"Rows needing opening weekend fetch: {len(needs_fetch)}")

    fetched = 0
    found   = 0

    for idx in needs_fetch:
        if args.limit and fetched >= args.limit:
            log.info(f"Reached --limit {args.limit}, stopping.")
            break

        row     = df.loc[idx]
        imdb_id = str(row["imdb_id"])
        title   = str(row.get("title", ""))
        year    = str(row.get("release_year", ""))

        log.info(f"[{fetched + 1}/{len(needs_fetch)}] {title} ({year})  {imdb_id}")

        gross = fetch_opening_weekend(imdb_id)
        fetched += 1

        if gross:
            log.info(f"  -> ${gross:,}")
            df.at[idx, "opening_weekend_domestic"] = gross
            found += 1
        else:
            log.info(f"  -> not found")

        time.sleep(args.delay)

        # Save every 25 rows so progress isn't lost
        if fetched % 25 == 0:
            # Recompute box_class for all rows that now have revenue
            df["box_class"] = df["opening_weekend_domestic"].apply(assign_box_class)
            df.to_csv(args.csv, index=False)
            log.info(f"  [checkpoint] saved at {fetched} fetches")

    # Final box_class pass over the whole DataFrame
    df["box_class"] = df["opening_weekend_domestic"].apply(assign_box_class)
    df.to_csv(args.csv, index=False)

    # Summary
    log.info("=" * 60)
    log.info(f"DONE.")
    log.info(f"  Fetched:                  {fetched} IMDb pages")
    log.info(f"  Opening weekend found:    {found} / {fetched}")
    log.info(f"  Total with revenue:       {df['opening_weekend_domestic'].notna().sum()} / {len(df)}")
    log.info(f"  Box class distribution:")
    for label in BOX_CLASS_LABELS:
        count = (df["box_class"] == label).sum()
        log.info(f"    {label:<12}  {count}")
    log.info(f"  CSV saved to: {args.csv}")
    log.info("=" * 60)


if __name__ == "__main__":
    main()
