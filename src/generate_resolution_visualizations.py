"""Generate spatial-resolution and gray-level quantization figures on the dev set."""

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt

from src.data import (
    discover_pairs,
    split_dev_test,
    load_image,
    load_mask,
    reduce_spatial_resolution,
    reduce_gray_levels
)

from src.pipeline import run
from src.metrics import iou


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


def spatial_figure(gray, gt):
    """Render degraded spatial resolutions (512..64) and Pipeline A/B/C masks.

    Args:
        gray: 2D uint8 grayscale image in ``[0, 255]``.
        gt: 2D boolean ground-truth nuclei mask for IoU titles.
    """

    sizes = [512, 256, 128, 64]

    fig, axes = plt.subplots(
        4, 4, figsize=(16, 16)
    )

    for col, size in enumerate(sizes):

        image = reduce_spatial_resolution(
            gray, size
        )

        axes[0, col].imshow(
            image,
            cmap="gray",
            vmin=0,
            vmax=255
        )

        axes[0, col].set_title(
            f"Resolution {size}x{size}"
        )

        for row, pipeline in enumerate(
            ["A", "B", "C"], start=1
        ):

            stages, _ = run(
                image, pipeline
            )

            mask = stages["mask"]

            axes[row, col].imshow(
                mask, cmap="gray"
            )

            axes[row, col].set_title(
                f"Pipeline {pipeline}\n"
                f"IoU = {iou(mask, gt):.3f}"
            )

    for ax in axes.ravel():
        ax.axis("off")

    fig.suptitle(
        "Spatial Resolution and Segmentation"
    )

    save(
        fig,
        "26_spatial_resolution.png"
    )


def gray_level_figure(gray, gt):
    """Render quantized gray-level images (256..2) and Pipeline A/B/C masks.

    Args:
        gray: 2D uint8 grayscale image in ``[0, 255]``.
        gt: 2D boolean ground-truth nuclei mask for IoU titles.
    """

    levels = [256, 64, 16, 4, 2]

    fig, axes = plt.subplots(
        4, 5, figsize=(20, 16)
    )

    for col, level in enumerate(levels):

        image = reduce_gray_levels(
            gray, level
        )

        axes[0, col].imshow(
            image,
            cmap="gray",
            vmin=0,
            vmax=255
        )

        axes[0, col].set_title(
            f"{level} Gray Levels"
        )

        for row, pipeline in enumerate(
            ["A", "B", "C"], start=1
        ):

            stages, _ = run(
                image, pipeline
            )

            mask = stages["mask"]

            axes[row, col].imshow(
                mask, cmap="gray"
            )

            axes[row, col].set_title(
                f"Pipeline {pipeline}\n"
                f"IoU = {iou(mask, gt):.3f}"
            )

    for ax in axes.ravel():
        ax.axis("off")

    fig.suptitle(
        "Gray-Level Quantization and Segmentation"
    )

    save(
        fig,
        "27_gray_level_resolution.png"
    )


def quantitative_figure():
    """Plot mean IoU and Dice curves across spatial and gray-level degradations."""

    rows = read_csv(
        "resolution_comparison.csv"
    )

    assert len(rows) == 24

    fig, axes = plt.subplots(
        2, 2, figsize=(14, 10)
    )

    configurations = [
        (
            "spatial",
            [512, 256, 128, 64],
            "Spatial Resolution"
        ),
        (
            "gray_levels",
            [256, 64, 16, 4, 2],
            "Gray Levels"
        )
    ]

    for col, (method, levels, title) in enumerate(
        configurations
    ):

        for row, metric in enumerate(
            ["mean_iou", "mean_dice"]
        ):

            ax = axes[row, col]

            for pipeline in ["A", "B", "C"]:

                values = []

                for index, level in enumerate(levels):

                    selected_method = (
                        "original"
                        if index == 0
                        else method
                    )

                    matches = [
                        r for r in rows
                        if r["pipeline"] == pipeline
                        and r["method"] == selected_method
                        and (
                            index == 0
                            or int(r["level"]) == level
                        )
                    ]

                    assert len(matches) == 1

                    values.append(
                        float(matches[0][metric])
                    )

                ax.plot(
                    range(len(levels)),
                    values,
                    marker="o",
                    label=f"Pipeline {pipeline}"
                )

            ax.set_xticks(
                range(len(levels)),
                [str(v) for v in levels]
            )

            ax.set_xlabel(title)

            ax.set_ylabel(
                metric.replace("_", " ").title()
            )

            ax.set_ylim(0, 1)

            ax.grid(alpha=0.3)
            ax.legend()

    fig.suptitle(
        "Resolution Robustness on 463 Development Images"
    )

    save(
        fig,
        "28_resolution_metrics.png"
    )


def image_quality_figure():
    """Plot log-scale mean MSE and mean PSNR (dB) across degradation levels."""

    rows = read_csv(
        "resolution_comparison.csv"
    )

    selected = [
        r for r in rows
        if r["pipeline"] == "A"
        and r["method"] != "original"
    ]

    assert len(selected) == 7

    labels = []

    for row in selected:

        if row["method"] == "spatial":

            labels.append(
                f"Spatial {row['level']}"
            )

        else:

            labels.append(
                f"Gray {row['level']}"
            )

    fig, axes = plt.subplots(
        1, 2, figsize=(15, 6)
    )

    axes[0].bar(
        labels,
        [float(r["mean_mse"]) for r in selected]
    )

    axes[0].set_yscale("log")
    axes[0].set_title("Mean MSE (Log Scale)")

    axes[1].bar(
        labels,
        [float(r["mean_psnr"]) for r in selected]
    )

    axes[1].set_title("Mean PSNR (dB)")

    for ax in axes:

        ax.tick_params(
            axis="x", rotation=35
        )

        ax.grid(
            axis="y", alpha=0.3
        )

    fig.suptitle(
        "Image Quality Under Resolution Degradation"
    )

    save(
        fig,
        "29_resolution_image_quality.png"
    )


def main():
    """Verify the dev split and export all four resolution-study figures."""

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

    spatial_figure(gray, gt)

    gray_level_figure(gray, gt)

    quantitative_figure()

    image_quality_figure()

    print("\nAll resolution figures saved.")
    print("Test set was not evaluated.")


if __name__ == "__main__":
    main()