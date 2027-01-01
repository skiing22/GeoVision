"""Download the hand-labelled part of Sen1Floods11 (446 chips).

Usage: python -m geovision.download --out data
"""
import argparse
import json
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

BUCKET = "sen1floods11"
ROOT = "v1.1/"
LAYERS = ("S1Hand", "LabelHand", "JRCWaterHand")
HAND = ROOT + "data/flood_events/HandLabeled/"
SPLITS = ROOT + "splits/flood_handlabeled/"


def list_objects(prefix):
    """Names and sizes of all public objects under a prefix."""
    found, token = [], None
    while True:
        query = {"prefix": prefix, "maxResults": 1000, "fields": "items(name,size),nextPageToken"}
        if token:
            query["pageToken"] = token
        url = f"https://storage.googleapis.com/storage/v1/b/{BUCKET}/o?{urllib.parse.urlencode(query)}"
        with urllib.request.urlopen(url, timeout=60) as response:
            page = json.load(response)
        found += [(i["name"], int(i["size"])) for i in page.get("items", []) if not i["name"].endswith("/")]
        token = page.get("nextPageToken")
        if not token:
            return found


def fetch(item, out, retries=4):
    """Download one file. Files that already have the right size are skipped."""
    name, size = item
    path = Path(out) / name[len(ROOT):]
    if path.exists() and path.stat().st_size == size:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    url = f"https://storage.googleapis.com/{BUCKET}/{urllib.parse.quote(name)}"
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=120) as response:
                data = response.read()
            if len(data) != size:
                raise OSError(f"{name}: got {len(data)} bytes, expected {size}")
            path.write_bytes(data)
            return path
        except OSError:
            if attempt == retries - 1:
                raise
            time.sleep(2 ** attempt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="data")
    args = parser.parse_args()

    items = list_objects(SPLITS)
    for layer in LAYERS:
        layer_items = list_objects(f"{HAND}{layer}/")
        print(f"{layer}: {len(layer_items)} files")
        if not layer_items:
            raise SystemExit(f"No files found for {layer}; the bucket layout may have changed.")
        items += layer_items
    with ThreadPoolExecutor(16) as pool:
        list(pool.map(lambda item: fetch(item, args.out), items))
    print(f"Done: {len(items)} files, {sum(s for _, s in items) / 1e6:.0f} MB in {args.out}/")


if __name__ == "__main__":
    main()
