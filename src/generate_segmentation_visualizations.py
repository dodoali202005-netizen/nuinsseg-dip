"""Generate point/line detection and morphological edge-linking figures."""

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt

from src.data import (
    discover_pairs,
    split_dev_test,
    load_image,
    load_mask
)

from src.metrics import iou
from src.segmentation import link_edges

from src.run_stage_comparisons import log_transform
from src.run_frequency_comparison import frequency_filter

from src.run_point_line_comparison import detect
from src.run_edge_comparison import detect_edges

from src.run_edge_linking_comparison import reconstruct_mask


OUT = Path("results/extended_visualizations")
EXP = Path("experiments")

OUT.mkdir(parents=True, exist_ok=True)


def save(fig, filename):
    """Apply tight layout, save a Matplotlib figure under ``OUT``, and close it.

    Args:
        fig: Matplotlib ``Figure`` instance to export.
        filename: Output PNG filename relative to ``results/extended_visualizations``.
    """

    fig.tight_layout()

    path = OUT / filename

    fig.savefig(
        path,
        dpi=180,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("Saved:", path)


def read_csv(filename):
    """Read a UTF-8 CSV file from ``experiments/`` into a list of row dicts.

    Args:
        filename: CSV filename relative to ``experiments/``.

    Returns:
        List of dictionaries parsed by ``csv.DictReader``.
    """

    with open(
        EXP / filename,
        newline="",
        encoding="utf-8"
    ) as f:

        return list(csv.DictReader(f))


def point_line_figure(gray, filtered, gt):
    """Plot isolated point and directional line detector masks for one dev image.

    Args:
        gray: 2D uint8 original grayscale image in ``[0, 255]``.
        filtered: 2D uint8 preprocessed grayscale image (log + ideal LPF D0=60).
        gt: 2D boolean ground-truth nuclei mask.
    """

    methods = [
        "point",
        "horizontal",
        "vertical",
        "diagonal_45",
        "diagonal_135",
        "combined_lines"
    ]

    fig, axes = plt.subplots(
        2, 4, figsize=(16, 8)
    )

    axes = axes.ravel()

    axes[0].imshow(gray, cmap="gray")
    axes[0].set_title("Original")

    axes[1].imshow(gt, cmap="gray")
    axes[1].set_title("Ground Truth Mask")

    for ax, method in zip(axes[2:], methods):

        edges = detect(filtered, method)

        ax.imshow(edges, cmap="gray")

        ax.set_title(
            method.replace("_", " ").title()
        )

    for ax in axes:
        ax.axis("off")

    fig.suptitle(
        "Point and Directional Line Detection"
    )

    save(
        fig,
        "23_point_line_detection.png"
    )


def edge_linking_figure(gray, filtered, gt):
    """Compare unlinked vs. closing-linked Prewitt edges and reconstructed masks.

    Args:
        gray: 2D uint8 original grayscale image in ``[0, 255]``.
        filtered: 2D uint8 preprocessed grayscale image (log + ideal LPF D0=60).
        gt: 2D boolean ground-truth nuclei mask for display and IoU titles.
    """

    edges = detect_edges(filtered, "prewitt")

    configurations = [
        ("No Linking", None, None),
        ("Square 3", 3, "square"),
        ("Square 5", 5, "square"),
        ("Square 7", 7, "square"),
        ("Disk 7", 7, "ellipse")
    ]

    fig, axes = plt.subplots(
        3, 6, figsize=(20, 10)
    )

    axes[0, 0].imshow(gray, cmap="gray")
    axes[0, 0].set_title("Original")

    axes[1, 0].imshow(gt, cmap="gray")
    axes[1, 0].set_title("Ground Truth")

    axes[2, 0].axis("off")

    for col, (name, size, shape) in enumerate(
        configurations, start=1
    ):

        if size is None:

            linked = edges.copy()

        else:

            linked = link_edges(
                edges,
                size,
                shape
            )

        mask = reconstruct_mask(linked)

        added = linked & ~edges

        axes[0, col].imshow(
            linked, cmap="gray"
        )

        axes[0, col].set_title(name)

        axes[1, col].imshow(
            mask, cmap="gray"
        )

        axes[1, col].set_title(
            f"IoU = {iou(mask, gt):.3f}"
        )

        axes[2, col].imshow(
            added, cmap="gray"
        )

        axes[2, col].set_title(
            "Added Edge Pixels"
        )

    for ax in axes.ravel():
        ax.axis("off")

    fig.suptitle(
        "Edge Linking and Mask Reconstruction"
    )

    save(
        fig,
        "24_edge_linking_comparison.png"
    )


def quantitative_figure():
    """Plot mean IoU, Dice, boundary F1, and edge component counts from CSV."""

    rows = read_csv(
        "edge_linking_comparison.csv"
    )

    labels = []
    ious = []
    dices = []
    f1s = []
    components = []

    for row in rows:

        if row["method"] == "none":

            label = "No Linking"

        else:

            shape = row["kernel_shape"]

            if shape == "ellipse":
                shape = "disk"

            label = (
                f"{shape} "
                f"{row['kernel_size']}"
            )

        labels.append(label)

        ious.append(
            float(row["mean_iou"])
        )

        dices.append(
            float(row["mean_dice"])
        )

        f1s.append(
            float(row["mean_boundary_f1"])
        )

        components.append(
            float(row["mean_components_after"])
        )

    fig, axes = plt.subplots(
        2, 2, figsize=(14, 10)
    )

    metrics = [
        (ious, "Mean IoU"),
        (dices, "Mean Dice"),
        (f1s, "Mean Boundary F1"),
        (components, "Mean Edge Components")
    ]

    for ax, (values, title) in zip(
        axes.ravel(), metrics
    ):

        ax.bar(labels, values)

        ax.set_title(title)

        ax.tick_params(
            axis="x", rotation=30
        )

        ax.grid(
            axis="y", alpha=0.3
        )

    fig.suptitle(
        "Edge Linking: Development Set Results"
    )

    save(
        fig,
        "25_edge_linking_metrics.png"
    )


def main():
    """Verify the dev split and export point/line and edge-linking figures."""

    pairs = discover_pairs("data/raw")

    dev, _ = split_dev_test(pairs)

    assert len(pairs) == 665
    assert len(dev) == 463

    expected = {
        (r["organ"], r["image"])
        for r in read_csv("baselines_dev.csv")
    }

    actual = {
        (r["organ"], r["image"].name)
        for r in dev
    }

    assert actual == expected

    record = next(
        r for r in dev
        if r["image"].name ==
        "human_jejunum_02.png"
    )

    gray = load_image(
        record["image"], "gray"
    )

    gt = load_mask(record["mask"])

    filtered = frequency_filter(
        log_transform(gray),
        "ideal",
        60,
        "lowpass"
    )

    point_line_figure(
        gray, filtered, gt
    )

    edge_linking_figure(
        gray, filtered, gt
    )

    quantitative_figure()

    print("\nAll segmentation figures saved.")
    print("Test set was not evaluated.")


if __name__ == "__main__":
    main()