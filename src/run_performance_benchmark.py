
"""Benchmark the frozen pipeline without changing evaluation artifacts."""

import csv
import hashlib
import importlib.util
import json
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np

from src.data import discover_pairs, split_dev_test, load_image, load_mask
from src.metrics import iou, dice
from src import optimize_pipelines as opt
from src.run_frequency_comparison import frequency_filter

ROOT = Path(__file__).resolve().parents[1]

config_path = ROOT / "configs" / "pipeline_final.json"
config_hash = hashlib.sha256(config_path.read_bytes()).hexdigest()
config = json.loads(config_path.read_text())

original_path = ROOT / "benchmarks" / "frequency_original.py"

spec = importlib.util.spec_from_file_location(
    "original", original_path
)
original = importlib.util.module_from_spec(spec)
spec.loader.exec_module(original)

pairs = discover_pairs(ROOT / "data" / "raw")
dev, test = split_dev_test(
    pairs, test_fraction=0.30, seed=42
)

assert len(dev) == 463
assert len(test) == 202

rows = []


def measure(gray, function):
    """Run the same frozen pipeline with one filter version."""

    with patch.object(opt, "frequency_filter", function):
        start = time.perf_counter()

        stages, measurements = opt.run_candidate(
            gray, "C", config.copy()
        )

        elapsed = (time.perf_counter() - start) * 1000

    return stages, measurements, elapsed


# Warm up both implementations.
warmup = load_image(dev[0]["image"], "gray")

for _ in range(3):
    measure(warmup, original.frequency_filter)
    measure(warmup, frequency_filter)

for i, record in enumerate(test):

    gray = load_image(record["image"], "gray")
    gt = load_mask(record["mask"])

    old_times = []
    new_times = []

    for repeat in range(3):

        if (i + repeat) % 2 == 0:
            old, old_m, old_ms = measure(
                gray, original.frequency_filter
            )
            new, new_m, new_ms = measure(
                gray, frequency_filter
            )
        else:
            new, new_m, new_ms = measure(
                gray, frequency_filter
            )
            old, old_m, old_ms = measure(
                gray, original.frequency_filter
            )

        assert old.keys() == new.keys()

        for stage in old:
            assert np.array_equal(
                old[stage], new[stage]
            ), f"Mismatch: {record['image']} - {stage}"

        assert old_m["count"] == new_m["count"]

        old_times.append(old_ms)
        new_times.append(new_ms)

    rows.append({
        "organ": record["organ"],
        "image": record["image"].name,
        "original_ms": float(np.median(old_times)),
        "optimized_ms": float(np.median(new_times)),
        "original_iou": iou(old["mask"], gt),
        "optimized_iou": iou(new["mask"], gt),
        "original_dice": dice(old["mask"], gt),
        "optimized_dice": dice(new["mask"], gt),
        "exact_match": True
    })

    if (i + 1) % 25 == 0:
        print(f"Processed {i + 1}/202", flush=True)

old_mean = float(np.mean([
    r["original_ms"] for r in rows
]))

new_mean = float(np.mean([
    r["optimized_ms"] for r in rows
]))

summary = {
    "images": len(rows),
    "repeats_per_image": 3,
    "exact_matches": len(rows),
    "original_mean_ms": old_mean,
    "optimized_mean_ms": new_mean,
    "runtime_reduction_pct": (1 - new_mean / old_mean) * 100,
    "speedup": old_mean / new_mean,
    "original_mean_iou": float(np.mean([
        r["original_iou"] for r in rows
    ])),
    "optimized_mean_iou": float(np.mean([
        r["optimized_iou"] for r in rows
    ])),
    "original_mean_dice": float(np.mean([
        r["original_dice"] for r in rows
    ])),
    "optimized_mean_dice": float(np.mean([
        r["optimized_dice"] for r in rows
    ]))
}

assert abs(summary["optimized_mean_iou"] - 0.410177) < 1e-6
assert abs(summary["optimized_mean_dice"] - 0.561410) < 1e-6

assert hashlib.sha256(
    config_path.read_bytes()
).hexdigest() == config_hash

out = ROOT / "experiments" / "bonus"
out.mkdir(parents=True, exist_ok=True)

with open(
    out / "performance_per_image.csv",
    "w", newline="", encoding="utf-8"
) as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)

with open(
    out / "performance_summary.csv",
    "w", newline="", encoding="utf-8"
) as f:
    writer = csv.DictWriter(f, fieldnames=summary.keys())
    writer.writeheader()
    writer.writerow(summary)

print("\n--- FINAL PERFORMANCE RESULTS ---")

for key, value in summary.items():
    print(f"{key}: {value}")

print("PASS: All intermediate stages and final masks identical")
print("PASS: Original IoU and Dice preserved")
print("PASS: Frozen configuration unchanged")
print("Benchmark results saved.")

