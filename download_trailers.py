"""
download_trailers.py
--------------------
Reads movies.csv produced by collect_metadata.py and downloads each trailer
via yt-dlp into /trailers/. Also backfills the trailer_length_sec
column in movies.csv using metadata extracted during download

Requirements:
  pip install yt-dlp pandas

Usage:
  python download_trailers.py
  python download_trailers.py --csv movies.csv --out trailers/ --quality 720
  python download_trailers.py --dry-run        # list what would be downloaded

Outputs:
  trailers/{imdb_id}_{year}_{safe_title}.mp4   — video file
  trailers/{imdb_id}_{year}_{safe_title}.info.json — yt-dlp metadata (auto-generated)
  download_log.csv                              — per-movie download status log
  movies.csv (updated)                          — trailer_length_sec column filled in
"""

import argparse
import json
import logging
import re
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def safe_stem(imdb_id: str, year: str, title: str) -> str:
    """
    Build a safe, consistent filename stem.
    Format: tt1234567_2022_The_Batman
    """
    clean_title = re.sub(r"[^\w\s-]", "", title).strip()
    clean_title = re.sub(r"\s+", "_", clean_title)[:60]
    return f"{imdb_id}_{year}_{clean_title}"


def check_yt_dlp() -> bool:
    """Make sure yt-dlp is installed and accessible."""
    try:
        result = subprocess.run(
            ["yt-dlp", "--version"],
            capture_output=True, text=True, timeout=5
        )
        return result.returncode == 0
    except FileNotFoundError:
        return False


def probe_video_info(url: str) -> dict | None:
    """
    Use yt-dlp --dump-json to get video metadata WITHOUT downloading.
    Returns parsed info dict or None.
    """
    try:
        result = subprocess.run(
            ["yt-dlp", "--dump-json", "--no-playlist", "--quiet", url],
            capture_output=True, text=True, timeout=30
        )
        if result.returncode == 0 and result.stdout.strip():
            return json.loads(result.stdout.strip())
    except (subprocess.TimeoutExpired, json.JSONDecodeError) as e:
        log.debug(f"probe_video_info failed for {url}: {e}")
    return None


def download_video(url: str, stem: str, out_dir: Path, quality: int = 720) -> tuple[bool, str, int | None]:
    """
    Download a YouTube video with yt-dlp.

    Returns:
        (success: bool, error_msg: str, duration_sec: int | None)

    Format selection logic:
      - Prefer mp4 at or below the requested quality
      - Fall back to best available if not found
      - Merge video+audio into mp4 container
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    output_template = str(out_dir / f"{stem}.%(ext)s")

    format_str = (
        f"bestvideo[height<={quality}][ext=mp4]+bestaudio[ext=m4a]"
        f"/bestvideo[height<={quality}]+bestaudio"
        f"/best[height<={quality}]"
        f"/best"
    )

    cmd = [
        "yt-dlp",
        "--format",               format_str,
        "--merge-output-format",  "mp4",
        "--output",               output_template,
        "--no-playlist",
        "--write-info-json",      # saves .info.json with duration etc.
        "--quiet",
        "--no-warnings",
        "--socket-timeout",       "30",
        "--retries",              "3",
        url,
    ]

    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
        if result.returncode == 0:
            # Try to extract duration from .info.json
            info_file = out_dir / f"{stem}.info.json"
            duration = None
            if info_file.exists():
                try:
                    with open(info_file) as f:
                        info = json.load(f)
                    duration = info.get("duration")  # seconds (int or float)
                    if duration:
                        duration = int(duration)
                except Exception:
                    pass
            return True, "", duration
        else:
            err = (result.stderr or result.stdout or "").strip()
            return False, err[:300], None
    except subprocess.TimeoutExpired:
        return False, "Timeout after 300s", None
    except Exception as e:
        return False, str(e), None


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="FilmNet trailer downloader")
    parser.add_argument("--csv",       default="movies.csv",
                        help="Input/output CSV from collect_metadata.py")
    parser.add_argument("--out",       default="trailers",
                        help="Directory to save trailer videos")
    parser.add_argument("--log",       default="download_log.csv",
                        help="Per-movie download log CSV")
    parser.add_argument("--quality",   type=int, default=720,
                        help="Max video height in pixels (default 720)")
    parser.add_argument("--limit",     type=int, default=None,
                        help="Stop after downloading N trailers (useful for testing)")
    parser.add_argument("--dry-run",   action="store_true",
                        help="Print what would be downloaded without doing it")
    parser.add_argument("--delay",     type=float, default=1.5,
                        help="Seconds to wait between downloads (default 1.5)")
    args = parser.parse_args()

    # Pre-run checks
    if not check_yt_dlp():
        raise SystemExit(
            "yt-dlp not found, install it"
        )

    if not Path(args.csv).exists():
        raise SystemExit(f"CSV not found: {args.csv}. Run collect_metadata.py first.")

    out_dir = Path(args.out)
    df = pd.read_csv(args.csv)

    # Load or init download log
    if Path(args.log).exists():
        log_df = pd.read_csv(args.log)
        already_done = set(log_df.loc[log_df["status"] == "success", "imdb_id"].astype(str))
        log_rows = log_df.to_dict("records")
        log.info(f"Resuming — {len(already_done)} previously successful downloads found")
    else:
        already_done = set()
        log_rows = []

    # Filter to rows with a trailer URL
    to_download = df[df["trailer_url"].notna()].copy()
    log.info(f"Movies with trailer URLs: {len(to_download)}")

    if args.dry_run:
        pending = [
            r for _, r in to_download.iterrows()
            if str(r.get("imdb_id", "")) not in already_done
        ]
        log.info(f"DRY RUN — would download {len(pending)} trailers:")
        for r in pending[:20]:
            log.info(f"  {r['title']} ({r['release_year']}) — {r['trailer_url']}")
        if len(pending) > 20:
            log.info(f"  ... and {len(pending) - 20} more")
        return

    downloaded = 0
    for _, row in to_download.iterrows():
        if args.limit and downloaded >= args.limit:
            log.info(f"Reached --limit {args.limit}, stopping.")
            break

        imdb_id = str(row.get("imdb_id", "") or "")
        tmdb_id = str(row.get("tmdb_id", "") or "")
        title = str(row.get("title",    "unknown") or "unknown")
        year = str(row.get("release_year", "") or "")
        url = row["trailer_url"]

        if imdb_id in already_done:
            log.debug(f"Already downloaded: {title} — skipping")
            continue

        stem = safe_stem(imdb_id or tmdb_id, year, title)
        log.info(f"Downloading [{downloaded + 1}]: {title} ({year})")
        log.info(f"  URL:  {url}")
        log.info(f"  File: {out_dir / stem}.mp4")

        success, error, duration = download_video(url, stem, out_dir, args.quality)

        status = "success" if success else "failed"
        log.info(f"  -> {status.upper()}" + (f" ({duration}s)" if duration else ""))
        if not success:
            log.warning(f"  Error: {error}")

        # Update duration in main DataFrame
        if duration is not None and imdb_id:
            df.loc[df["imdb_id"] == imdb_id, "trailer_length_sec"] = duration
        elif duration is not None and tmdb_id:
            df.loc[df["tmdb_id"].astype(str) == tmdb_id, "trailer_length_sec"] = duration

        log_rows.append({
            "imdb_id":       imdb_id,
            "tmdb_id":       tmdb_id,
            "title":         title,
            "release_year":  year,
            "trailer_url":   url,
            "filename":      f"{stem}.mp4" if success else "",
            "duration_sec":  duration,
            "status":        status,
            "error":         error[:300] if not success else "",
        })

        downloaded += 1

        # Incremental saves every 10 downloads
        if downloaded % 10 == 0:
            pd.DataFrame(log_rows).to_csv(args.log, index=False)
            df.to_csv(args.csv, index=False)
            log.info(f"  [checkpoint] {downloaded} downloads so far")

        time.sleep(args.delay)

    # Final save
    pd.DataFrame(log_rows).to_csv(args.log, index=False)
    df.to_csv(args.csv, index=False)

    # Summary
    success_count = sum(1 for r in log_rows if r["status"] == "success")
    fail_count    = sum(1 for r in log_rows if r["status"] == "failed")
    log.info("=" * 60)
    log.info(f"DONE, {success_count} successful, {fail_count} failed")
    log.info(f"Trailers saved to: {out_dir.resolve()}")
    log.info(f"Download log:      {args.log}")
    log.info(f"movies.csv updated with trailer_length_sec column.")
    log.info("=" * 60)

    if fail_count > 0:
        log.info(f"\nFailed downloads (re-run the script to retry automatically):")
        for r in log_rows:
            if r["status"] == "failed":
                log.info(f"  {r['title']} — {r['error'][:80]}")


if __name__ == "__main__":
    main()
