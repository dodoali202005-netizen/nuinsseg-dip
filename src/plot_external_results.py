
"""Visualize external dataset generalization results."""

from pathlib import Path

import pandas as pd
import numpy as np
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]

summary = pd.read_csv(
    ROOT / "experiments/bonus/external_summary.csv"
)

data = pd.read_csv(
    ROOT / "experiments/bonus/external_per_image.csv"
)

out = ROOT / "results/bonus/generalization"
out.mkdir(parents=True, exist_ok=True)

# Graph 1: Cross-dataset comparison

fig, ax = plt.subplots(figsize=(8, 5))

x = np.arange(2)

external = summary[
    summary["method"] == "frozen_C"
].iloc[0]

a = ax.bar(
    x - 0.18,
    [0.4101773328514487, 0.5614097797580054],
    width=0.36,
    label="NuInsSeg",
    color="#64748b"
)

b = ax.bar(
    x + 0.18,
    [external["mean_iou"], external["mean_dice"]],
    width=0.36,
    label="MoNuSeg",
    color="#16a34a"
)

ax.bar_label(a, fmt="%.3f", padding=4)
ax.bar_label(b, fmt="%.3f", padding=4)

ax.set_xticks(x, ["IoU", "Dice"])
ax.set_ylim(0, 1)
ax.set_title("Cross-Dataset Generalization")
ax.legend()

fig.tight_layout()
fig.savefig(out / "dataset_comparison.png", dpi=200)
plt.close(fig)

# Graph 2: External baseline comparison

fig, ax = plt.subplots(figsize=(9, 5))

bars = ax.bar(
    ["Trivial", "Otsu + Opening", "Frozen C"],
    summary["mean_iou"],
    color=["#94a3b8", "#64748b", "#16a34a"]
)

ax.bar_label(bars, fmt="%.3f", padding=5)
ax.set_ylim(0, 0.8)
ax.set_ylabel("Mean IoU")
ax.set_title("MoNuSeg Baseline Comparison")

fig.tight_layout()
fig.savefig(out / "baseline_comparison.png", dpi=200)
plt.close(fig)

# Graph 3: Per-image results

selected = data[
    data["method"] == "frozen_C"
].sort_values("iou")

fig, ax = plt.subplots(figsize=(10, 7))

ax.barh(
    selected["image"].str.replace(".tif", "", regex=False),
    selected["iou"],
    color="#16a34a"
)

ax.axvline(
    external["mean_iou"],
    linestyle="--",
    color="#dc2626",
    label="Mean IoU"
)

ax.set_xlim(0, 0.8)
ax.set_xlabel("IoU")
ax.set_title("External Dataset — Per-Image Performance")
ax.legend()

fig.tight_layout()
fig.savefig(out / "per_image_iou.png", dpi=200)
plt.close(fig)

# Graph 4: Count error comparison

fig, ax = plt.subplots(figsize=(8, 5))

bars = ax.bar(
    ["Trivial", "Otsu + Opening", "Frozen C"],
    summary["count_mae"],
    color=["#94a3b8", "#64748b", "#16a34a"]
)

ax.bar_label(bars, fmt="%.2f", padding=5)
ax.set_ylabel("Mean Absolute Count Error")
ax.set_title("MoNuSeg Nuclei Counting Error")

fig.tight_layout()
fig.savefig(out / "count_error.png", dpi=200)
plt.close(fig)

print("PASS: 4 generalization graphs generated")
print(out)
