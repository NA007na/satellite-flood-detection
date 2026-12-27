"""Download Sen1Floods11 radar images with their hand-drawn labels.

    python download_data.py           90 test and 15 Bolivia images, about 160 MB
    python download_data.py --all     training and validation images too, about 700 MB
    python download_data.py --small   5 of each, for a quick check

Safe to stop and run again: files that already arrived are skipped.
"""
import argparse
import csv
import io
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor

from shared import config

BUCKET = "https://storage.googleapis.com/sen1floods11"
LISTING = "https://storage.googleapis.com/storage/v1/b/sen1floods11/o?"
SPLIT_FOLDER = "v1.1/splits/flood_handlabeled/"
GUESSED = {s: f"{SPLIT_FOLDER}flood_{s}_data.csv" for s in ("train", "valid", "test", "bolivia")}


def fetch(url, tries=4):
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=90) as reply:
                return reply.read()
        except urllib.error.HTTPError as error:
            if error.code in (403, 404):
                raise
            last = error
        except OSError as error:
            last = error
        time.sleep(2 * (attempt + 1))
    raise last


def find_split_files():
    """Ask the dataset which list files it has; fall back to the usual names."""
    try:
        query = urllib.parse.urlencode({"prefix": SPLIT_FOLDER, "fields": "items(name)"})
        names = [i["name"] for i in json.loads(fetch(LISTING + query)).get("items", [])]
    except (OSError, ValueError):
        names = []
    found = {}
    for split in GUESSED:
        hits = [n for n in names if n.endswith(".csv") and split in n.rsplit("/", 1)[-1]]
        found[split] = hits[0] if hits else GUESSED[split]
    return found


def save_one(job):
    folder, name, target = job
    if target.exists():
        return
    data = fetch(f"{BUCKET}/v1.1/data/flood_events/HandLabeled/{folder}/{name}")
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(".part")
    partial.write_bytes(data)
    partial.replace(target)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--small", action="store_true")
    args = parser.parse_args()
    splits = ("test", "bolivia", "train", "valid") if args.all else ("test", "bolivia")
    limit = 5 if args.small else None

    jobs = []
    files = find_split_files()
    for split in splits:
        path = files[split]
        try:
            text = fetch(f"{BUCKET}/{path}").decode("utf-8-sig")
        except OSError as error:
            raise SystemExit(f"Could not read the {split} list:\n  {BUCKET}/{path}\n  {error}")
        rows = [[c.strip() for c in r] for r in csv.reader(io.StringIO(text)) if len(r) >= 2]
        rows = [r for r in rows if r[0].endswith(".tif")]
        for radar, label in rows[:limit]:
            base = config.REAL_DIR / split
            jobs.append(("S1Hand", radar, base / "S1Hand" / radar))
            jobs.append(("LabelHand", label, base / "LabelHand" / label))

    print(f"{len(jobs)} files to check")
    failed = 0
    with ThreadPoolExecutor(8) as pool:
        waiting = [(job, pool.submit(save_one, job)) for job in jobs]
        for i, (job, result) in enumerate(waiting, 1):
            try:
                result.result()
            except OSError as error:
                failed += 1
                print(f"\nFailed: {job[1]} ({error})")
            print(f"\r{i}/{len(jobs)}", end="", flush=True)
    print()
    if failed:
        raise SystemExit(f"{failed} files failed. Run this again to retry them.")
    print(f"DONE. All images are in {config.REAL_DIR}")


if __name__ == "__main__":
    main()
