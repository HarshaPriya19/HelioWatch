"""Download one year of NREL PVDAQ system 10 and store a 15-minute CSV.

Source files are one-minute daily CSVs. They are averaged to 15 minutes
and only the combined file is kept, so the laptop does not hold hundreds
of raw files.
"""

from __future__ import annotations

import io
import urllib.request
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

YEAR = "2013"
SYSTEM_ID = 10
PREFIX = f"pvdaq/csv/pvdata/system_id={SYSTEM_ID}/year={YEAR}/"
OUT = Path(__file__).resolve().parents[1] / "data" / "raw" / f"system_{SYSTEM_ID}_{YEAR}_15min.csv"
NS = {"s": "http://s3.amazonaws.com/doc/2006-03-01/"}


def list_keys() -> list[str]:
    keys: list[str] = []
    token = None
    while True:
        url = f"https://oedi-data-lake.s3.amazonaws.com/?list-type=2&prefix={PREFIX}&max-keys=1000"
        if token:
            url += "&continuation-token=" + urllib.request.quote(token, safe="")
        with urllib.request.urlopen(url, timeout=60) as response:
            root = ET.fromstring(response.read())
        for content in root.findall("s:Contents", NS):
            key = content.find("s:Key", NS).text
            if key.endswith(".csv"):
                keys.append(key)
        if root.find("s:IsTruncated", NS).text != "true":
            break
        token = root.find("s:NextContinuationToken", NS).text
    return keys


def fetch_day(key: str) -> pd.DataFrame:
    url = "https://oedi-data-lake.s3.amazonaws.com/" + key
    with urllib.request.urlopen(url, timeout=60) as response:
        frame = pd.read_csv(io.BytesIO(response.read()))
    frame["measured_on"] = pd.to_datetime(frame["measured_on"], errors="coerce")
    frame = frame.dropna(subset=["measured_on"]).set_index("measured_on").sort_index()
    numeric = frame.select_dtypes(include="number")
    numeric = numeric.resample("15min").mean()
    return numeric.reset_index()


def main() -> None:
    keys = list_keys()
    print(f"days {len(keys)}")
    frames = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = {pool.submit(fetch_day, key): key for key in keys}
        done = 0
        for future in as_completed(futures):
            frames.append(future.result())
            done += 1
            if done % 40 == 0 or done == len(keys):
                print(f"downloaded {done}/{len(keys)}")
    combined = pd.concat(frames, ignore_index=True)
    combined = combined.sort_values("measured_on").drop_duplicates("measured_on")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(OUT, index=False)
    print(f"rows {len(combined)} wrote {OUT}")


if __name__ == "__main__":
    main()
