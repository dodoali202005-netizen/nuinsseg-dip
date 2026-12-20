"""Generate publication-ready compression comparison figures."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "bonus" / "compression"


def main():
    """Plot measured compression sizes, ratios, and savings."""
    OUT.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(
        ROOT / "experiments/bonus/compression_summary.csv"
    )

    colors = ["#2563eb", "#64748b", "#9333ea", "#0d9488"]

    plots = [
        (
            "overall_ratio",
            "Compression Ratio",
            "Original / Compressed Size",
            "compression_ratio.png",
        ),
        (
            "space_saving_pct",
            "Storage Space Saving",
            "Space Saving (%)",
            "space_saving.png",
        ),
    ]

    for column, title, ylabel, filename in plots:
        fig, ax = plt.subplots(figsize=(9, 5))

        bars = ax.bar(
            df["method"], df[column], color=colors
        )

        ax.bar_label(bars, fmt="%.2f", padding=4)
        ax.set_title(title + " - 202 Test Masks")
        ax.set_ylabel(ylabel)
        ax.set_ylim(0, df[column].max() * 1.15)
        ax.grid(axis="y", alpha=0.2)

        fig.tight_layout()
        fig.savefig(OUT / filename, dpi=300)
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5))

    names = ["Original"] + df["method"].tolist()

    sizes = [df["original_bytes"].iloc[0] / 1e6]
    sizes += (df["compressed_bytes"] / 1e6).tolist()

    bars = ax.bar(
        names, sizes, color=["#94a3b8"] + colors
    )

    ax.bar_label(bars, fmt="%.2f", padding=4)
    ax.set_ylabel("Total Storage (MB)")
    ax.set_title("Lossless Compression Storage Comparison")
    ax.set_ylim(0, max(sizes) * 1.15)
    ax.grid(axis="y", alpha=0.2)

    fig.tight_layout()
    fig.savefig(OUT / "storage_comparison.png", dpi=300)
    plt.close(fig)

    print("3 compression figures saved to:", OUT)


if __name__ == "__main__":
    main()
