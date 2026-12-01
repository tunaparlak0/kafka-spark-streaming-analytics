"""Create a reproducible random sample of the flights dataset.

Usage:
    python scripts/make_sample.py [--rows 1000000] [--seed 42]

Reads  data/raw/flights_sample_3m.csv
Writes data/processed/flights_1m.csv, sorted by flight date and scheduled
departure time so the producer can replay flights in chronological order.
"""
import argparse
import csv
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "data" / "raw" / "flights_sample_3m.csv"
DST_DIR = ROOT / "data" / "processed"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=1_000_000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    with SRC.open(newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        rows = list(reader)

    random.seed(args.seed)
    sample = random.sample(rows, min(args.rows, len(rows)))

    date_i = header.index("FL_DATE")
    dep_i = header.index("CRS_DEP_TIME")
    sample.sort(key=lambda r: (r[date_i], int(r[dep_i])))

    DST_DIR.mkdir(parents=True, exist_ok=True)
    dst = DST_DIR / f"flights_{len(sample) // 1000}k.csv"
    if len(sample) % 1_000_000 == 0:
        dst = DST_DIR / f"flights_{len(sample) // 1_000_000}m.csv"
    with dst.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(sample)

    print(f"{len(rows):,} rows read -> {len(sample):,} rows written to {dst}")


if __name__ == "__main__":
    main()
