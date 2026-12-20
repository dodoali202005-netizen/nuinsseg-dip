
"""Visualize pipeline performance optimization results."""

from pathlib import Path
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]

data = pd.read_csv(
    ROOT / "experiments/bonus/performance_per_image.csv"
)

summary = pd.read_csv(
    ROOT / "experiments/bonus/performance_summary.csv"
).iloc[0]

out = ROOT / "results/bonus/performance"
out.mkdir(parents=True, exist_ok=True)

# Graph 1: Runtime comparison
fig, ax = plt.subplots(figsize=(8, 5))

values = [
    summary["original_mean_ms"],
    summary["optimized_mean_ms"]
]

bars = ax.bar(
    ["Original", "Optimized"],
    values,
    color=["#64748b", "#16a34a"]
)

ax.bar_label(bars, fmt="%.2f ms", padding=5)
ax.set_ylim(0, max(values) * 1.25)
ax.set_ylabel("Runtime per image (ms)")
ax.set_title("Full Pipeline Runtime Comparison")

fig.tight_layout()
fig.savefig(out / "runtime_comparison.png", dpi=200)
plt.close(fig)

# Graph 2: Per-image runtime distribution
fig, ax = plt.subplots(figsize=(9, 5))

ax.hist(
    data["original_ms"],
    bins=25, alpha=0.6, label="Original"
)

ax.hist(
    data["optimized_ms"],
    bins=25, alpha=0.6, label="Optimized"
)

ax.set_xlabel("Runtime (ms)")
ax.set_ylabel("Number of images")
ax.set_title("Runtime Distribution — 202 Test Images")
ax.legend()

fig.tight_layout()
fig.savefig(out / "runtime_distribution.png", dpi=200)
plt.close(fig)

# Graph 3: Accuracy preservation
fig, ax = plt.subplots(figsize=(8, 5))

ax.bar(
    [-0.18, 0.82],
    [
        summary["original_mean_iou"],
        summary["original_mean_dice"]
    ],
    width=0.36,
    label="Original"
)

ax.bar(
    [0.18, 1.18],
    [
        summary["optimized_mean_iou"],
        summary["optimized_mean_dice"]
    ],
    width=0.36,
    label="Optimized"
)

ax.set_xticks([0, 1], ["IoU", "Dice"])
ax.set_ylim(0, 1)
ax.set_title("Segmentation Accuracy Preserved")
ax.legend()

fig.tight_layout()
fig.savefig(out / "accuracy_preservation.png", dpi=200)
plt.close(fig)

print("PASS: 3 performance graphs generated")
print(out)
