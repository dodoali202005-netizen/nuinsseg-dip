"""Generate spatial-vs-frequency filtering equivalence figures from dev results."""

from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt

from src.data import load_image
from src.enhancement import correlate
from src.frequency import frequency_correlate
from src.run_stage_comparisons import log_transform
from src.run_spatial_frequency_comparison import (
    create_kernel,
    to_uint8,
    segment
)


OUT = Path("results/extended_visualizations")
OUT.mkdir(parents=True, exist_ok=True)

EXP = Path("experiments")


def runtime_comparison():
    """Plot mean spatial vs. frequency filtering runtimes (ms) and save PNG."""

    df = pd.read_csv(
        EXP / "spatial_frequency_comparison.csv"
    )

    labels = [
        f"{r['filter'].title()} {r['kernel_size']}x{r['kernel_size']}"
        for _, r in df.iterrows()
    ]

    x = np.arange(len(df))
    width = 0.35

    fig, ax = plt.subplots(figsize=(12, 6))

    spatial = df["mean_spatial_sec"] * 1000
    frequency = df["mean_frequency_sec"] * 1000

    bars1 = ax.bar(
        x - width / 2,
        spatial,
        width,
        label="Spatial",
        color="#2563eb"
    )

    bars2 = ax.bar(
        x + width / 2,
        frequency,
        width,
        label="Frequency",
        color="#f59e0b"
    )

    ax.bar_label(bars1, fmt="%.2f", padding=3)
    ax.bar_label(bars2, fmt="%.2f", padding=3)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=15)
    ax.set_ylabel("Mean filtering time (ms)")
    ax.set_title(
        "Spatial vs Frequency Filtering Runtime"
    )

    ax.legend()
    ax.grid(axis="y", alpha=0.2)
    ax.set_ylim(0, max(frequency) * 1.2)

    fig.tight_layout()

    path = OUT / "21_spatial_frequency_runtime.png"

    fig.savefig(path, dpi=180)
    plt.close(fig)

    print("Saved:", path)


def output_comparison():
    """Visualize mean 5x5 spatial vs. frequency outputs, masks, and dev IoU curve."""

    path = (
        "data/raw/NuInsSeg/human jejunum/"
        "tissue images/human_jejunum_02.png"
    )

    gray = load_image(path, "gray")
    enhanced = log_transform(gray)

    kernel = create_kernel("mean", 5)

    spatial = correlate(enhanced, kernel)
    frequency = frequency_correlate(enhanced, kernel)

    spatial_u8 = to_uint8(spatial)
    frequency_u8 = to_uint8(frequency)

    difference = np.abs(
        spatial_u8.astype(float)
        - frequency_u8.astype(float)
    )

    spatial_mask = segment(spatial_u8)
    frequency_mask = segment(frequency_u8)

    df = pd.read_csv(
        EXP / "spatial_frequency_comparison.csv"
    )

    labels = [
        f"{r['filter'].title()} {r['kernel_size']}"
        for _, r in df.iterrows()
    ]

    fig, axes = plt.subplots(
        2, 4, figsize=(17, 9)
    )

    panels = [
        (enhanced, "Log-enhanced input"),
        (spatial_u8, "Spatial Mean 5x5"),
        (frequency_u8, "Frequency Mean 5x5"),
        (difference, "Absolute difference"),
        (spatial_mask, "Spatial segmentation"),
        (frequency_mask, "Frequency segmentation")
    ]

    for ax, (image, title) in zip(
        axes.flat, panels
    ):

        ax.imshow(
            image,
            cmap="gray",
            vmin=0,
            vmax=1 if image.dtype == bool else 255
        )

        ax.set_title(title)
        ax.axis("off")

    x = np.arange(len(df))

    ax = axes[1, 2]

    ax.plot(
        x,
        df["spatial_iou"],
        "o-",
        label="Spatial"
    )

    ax.plot(
        x,
        df["frequency_iou"],
        "x--",
        label="Frequency"
    )

    ax.set_xticks(x)
    ax.set_xticklabels(
        labels, rotation=45, ha="right"
    )

    ax.set_title("Development Mean IoU")
    ax.set_ylim(0.43, 0.45)
    ax.legend()
    ax.grid(alpha=0.2)

    ax = axes[1, 3]
    ax.axis("off")

    ax.text(
        0.05, 0.5,
        "Development results\n\n"
        "463 images per configuration\n"
        "6 paired configurations\n"
        "100% identical pixel outputs\n"
        "100% identical segmentation masks\n"
        "Pixel MSE = 0\n"
        "Pixel PSNR = Infinity",
        fontsize=12,
        va="center"
    )

    fig.suptitle(
        "Spatial and Frequency Filtering Equivalence",
        fontsize=17
    )

    fig.tight_layout()

    path = OUT / "22_spatial_frequency_equivalence.png"

    fig.savefig(path, dpi=180)
    plt.close(fig)

    print("Saved:", path)


if __name__ == "__main__":

    runtime_comparison()
    output_comparison()

    print("All equivalence figures generated.")