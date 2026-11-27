"""Evaluate both baselines on the DEVELOPMENT set and log per-image IoU to CSV.

Usage: python -m src.run_baselines --root data/raw --author your_name
The test set is deliberately not touched here.
"""
import argparse
import csv
import time
from datetime import date

import numpy as np

from src.baselines import simple_baseline, trivial_baseline
from src.data import discover_pairs, load_image, load_mask, split_dev_test
from src.metrics import dice, iou


def main():
    """Run both baselines on the dev split and write experiments/baselines_dev.csv."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/raw")
    ap.add_argument("--out", default="experiments/baselines_dev.csv")
    ap.add_argument("--author", default="unknown")
    a = ap.parse_args()

    dev, _test = split_dev_test(discover_pairs(a.root), 0.30, 42)
    rows = []
    for name, fn in [("trivial_t127", trivial_baseline), ("otsu_open3", simple_baseline)]:
        for p in dev:
            gray = load_image(p["image"], "gray")
            gt = load_mask(p["mask"])
            t0 = time.perf_counter()
            pred = fn(gray)
            dt = time.perf_counter() - t0
            rows.append([date.today().isoformat(), a.author, name, p["organ"],
                         p["image"].name, round(iou(pred, gt), 4),
                         round(dice(pred, gt), 4), round(dt, 5)])
    with open(a.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["date", "author", "method", "organ", "image", "iou", "dice", "sec"])
        w.writerows(rows)
    for name in ("trivial_t127", "otsu_open3"):
        v = [r[5] for r in rows if r[2] == name]
        print(f"{name}: mean IoU {np.mean(v):.3f} +- {np.std(v):.3f} (n={len(v)})")


if __name__ == "__main__":
    main()
