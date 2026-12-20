
"""Generate additional development-set visual evidence."""

import csv
import cv2
import numpy as np
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from pathlib import Path

from src.data import (
    discover_pairs,
    split_dev_test,
    load_image,
    load_mask
)

from src.metrics import iou, dice

from src.enhancement import (
    negative,
    gamma,
    stretch,
    equalize
)

from src.frequency import spectrum

from src.pipeline import run

from src.run_stage_comparisons import log_transform

from src.run_frequency_comparison import frequency_filter

from src.run_smoothing_comparison import smooth

from src.run_extended_restoration import restore

from src.data import add_noise
from src.metrics import mse as calculate_mse, psnr_from_mse as calculate_psnr


OUT = Path("results/extended_visualizations")
EXP = Path("experiments")

SEED = 42
DPI = 180

OUT.mkdir(parents=True, exist_ok=True)


def save_figure(fig, filename):
    """Apply tight layout, save figure at ``DPI`` under ``OUT``, and close it.

    Args:
        fig: Matplotlib ``Figure`` instance to save.
        filename: Output PNG filename relative to ``results/extended_visualizations``.
    """

    path = OUT / filename

    fig.tight_layout()

    fig.savefig(
        path,
        dpi=DPI,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("Saved:", path)


# ==========================================
# 1. HISTOGRAM COMPARISON
# ==========================================

def histogram_comparison(gray):
    """Plot original and enhanced grayscale images alongside 256-bin histograms.

    Compares original, negative, log transform, gamma (0.7), contrast stretching,
    histogram equalization, and CLAHE (clipLimit=2.0, tileGridSize=(8, 8)).

    Args:
        gray: 2D uint8 grayscale image with values in ``[0, 255]``.
    """

    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )

    images = [

        ("Original", gray),

        ("Negative", negative(gray)),

        ("Log Transform", log_transform(gray)),

        ("Gamma = 0.7", gamma(gray, 0.7)),

        ("Contrast Stretching", stretch(gray)),

        ("Histogram Equalization", equalize(gray)),

        ("CLAHE", clahe.apply(gray))

    ]

    fig, axes = plt.subplots(
        len(images),
        2,
        figsize=(12, 24)
    )

    for index, (name, image) in enumerate(images):

        axes[index, 0].imshow(
            image,
            cmap="gray",
            vmin=0,
            vmax=255
        )

        axes[index, 0].set_title(name)

        axes[index, 0].axis("off")

        axes[index, 1].hist(
            image.ravel(),
            bins=256,
            range=(0, 256),
            color="steelblue"
        )

        axes[index, 1].set_xlim(0, 255)

        axes[index, 1].set_xlabel(
            "Pixel intensity"
        )

        axes[index, 1].set_ylabel(
            "Pixel count"
        )

        axes[index, 1].set_title(
            f"{name} Histogram"
        )

    fig.suptitle(
        "Intensity Transformation and Histogram Analysis",
        fontsize=16
    )

    save_figure(
        fig,
        "13_histogram_comparison.png"
    )


# ==========================================
# 2. FREQUENCY SPECTRUM COMPARISON
# ==========================================

def frequency_comparison(gray):
    """Plot log-enhanced input and ideal/Butterworth/Gaussian filtered spectra.

    Evaluates both low-pass and high-pass modes at cutoff ``D0=60`` and shares
    a common ``vmax`` across all log-magnitude spectrum panels.

    Args:
        gray: 2D uint8 grayscale image with values in ``[0, 255]``.
    """

    enhanced = log_transform(gray)

    images = [
        ("Log-enhanced input", enhanced)
    ]

    for method in [
        "ideal",
        "butterworth",
        "gaussian"
    ]:

        for mode in [
            "lowpass",
            "highpass"
        ]:

            filtered = frequency_filter(
                enhanced,
                method,
                60,
                mode
            )

            images.append((
                f"{method.title()} {mode} D0=60",
                filtered
            ))

    spectra = [
        spectrum(image)
        for _, image in images
    ]

    vmax = max(
        float(s.max())
        for s in spectra
    )

    fig, axes = plt.subplots(
        len(images),
        2,
        figsize=(12, 24)
    )

    for index, (name, image) in enumerate(images):

        axes[index, 0].imshow(
            image,
            cmap="gray",
            vmin=0,
            vmax=255
        )

        axes[index, 0].set_title(name)

        axes[index, 0].axis("off")

        axes[index, 1].imshow(
            spectra[index],
            cmap="magma",
            vmin=0,
            vmax=vmax
        )

        axes[index, 1].set_title(
            "Log Magnitude Spectrum"
        )

        axes[index, 1].axis("off")

    fig.suptitle(
        "Spatial Images and Frequency Spectra",
        fontsize=16
    )

    save_figure(
        fig,
        "14_frequency_spectrum_comparison.png"
    )


# ==========================================
# 3. ALL RESTORATION FILTERS
# ==========================================

def restoration_comparison(gray):
    """Render restoration filter panels for Gaussian and salt-and-pepper noise.

    Uses ``SEED=42`` with Gaussian sigma=20 and salt-and-pepper level=0.05,
    comparing seven 3x3 filters and annotating each panel with MSE and PSNR.

    Args:
        gray: 2D uint8 clean reference grayscale image in ``[0, 255]``.
    """

    noise_configs = [

        ("gaussian", 20),

        ("salt_pepper", 0.05)

    ]

    methods = [

        "mean",
        "gaussian",
        "median",
        "min",
        "max",
        "midpoint",
        "alpha_trimmed"

    ]

    for noise_type, level in noise_configs:

        noisy = add_noise(
            gray,
            noise_type,
            level,
            SEED
        )

        images = [

            ("Original", gray),

            ("Noisy input", noisy)

        ]

        for method in methods:

            if method in [
                "mean",
                "gaussian",
                "median"
            ]:

                restored = smooth(
                    noisy,
                    method,
                    3
                )

            else:

                restored = restore(
                    noisy,
                    method,
                    3
                )

            images.append((
                method,
                restored
            ))

        fig, axes = plt.subplots(
            3,
            3,
            figsize=(15, 13)
        )

        for ax, (name, image) in zip(
            axes.ravel(),
            images
        ):

            mse = calculate_mse(
                gray,
                image
            )

            psnr = calculate_psnr(mse)

            ax.imshow(
                image,
                cmap="gray",
                vmin=0,
                vmax=255
            )

            ax.set_title(
                f"{name}\n"
                f"MSE={mse:.2f}, "
                f"PSNR={psnr:.2f} dB"
            )

            ax.axis("off")

        fig.suptitle(
            f"Restoration Filters: "
            f"{noise_type}, level={level}",
            fontsize=16
        )

        filename = (

            "15_gaussian_restoration.png"

            if noise_type == "gaussian"

            else "16_salt_pepper_restoration.png"

        )

        save_figure(fig, filename)


# ==========================================
# 4. QUANTITATIVE RESTORATION CHARTS
# ==========================================

def restoration_charts():
    """Plot mean MSE, PSNR, IoU, and Dice curves from combined restoration CSV.

    Reads all 48 configurations from
    ``experiments/combined_restoration_comparison.csv`` and saves separate
    charts for Gaussian and salt-and-pepper noise regimes.
    """

    with open(
        EXP / "combined_restoration_comparison.csv",
        newline="",
        encoding="utf-8-sig"
    ) as f:

        rows = list(csv.DictReader(f))

    if len(rows) != 48:
        raise ValueError(
            "Expected 48 restoration configurations"
        )

    methods = [

        "none",
        "mean",
        "gaussian",
        "median",
        "min",
        "max",
        "midpoint",
        "alpha_trimmed"

    ]

    metrics = [

        ("mean_mse", "Mean MSE"),

        ("mean_psnr", "Mean PSNR (dB)"),

        ("mean_iou", "Mean IoU"),

        ("mean_dice", "Mean Dice")

    ]

    for noise_type, levels in [

        ("gaussian", [10, 20, 30]),

        ("salt_pepper", [0.01, 0.03, 0.05])

    ]:

        fig, axes = plt.subplots(
            2,
            2,
            figsize=(17, 12)
        )

        for ax, (key, label) in zip(
            axes.ravel(),
            metrics
        ):

            for method in methods:

                values = []

                for level in levels:

                    matches = [

                        r for r in rows

                        if r["noise_type"] == noise_type

                        and float(r["noise_level"]) == level

                        and r["method"] == method

                    ]

                    if len(matches) != 1:
                        raise ValueError(
                            "Missing or duplicate result"
                        )

                    values.append(
                        float(matches[0][key])
                    )

                ax.plot(
                    levels,
                    values,
                    marker="o",
                    label=method
                )

            ax.set_title(label)

            ax.set_xlabel("Noise level")

            ax.set_ylabel(label)

            ax.set_xticks(levels)

            ax.grid(alpha=0.3)

            ax.legend(fontsize=8)

            if key in [
                "mean_iou",
                "mean_dice"
            ]:

                ax.set_ylim(0, 1)

        fig.suptitle(
            f"Quantitative Restoration Results: "
            f"{noise_type}",
            fontsize=16
        )

        filename = (

            "17_gaussian_metrics.png"

            if noise_type == "gaussian"

            else "18_salt_pepper_metrics.png"

        )

        save_figure(fig, filename)


# ==========================================
# 5. OPTIMIZED PIPELINES COMPARISON
# ==========================================

def error_overlay(gray, pred, gt):
    """Blend RGB TP/FP/FN masks onto a grayscale image converted to RGB.

    Uses alpha=0.65 with green ``[0, 255, 0]`` for TP, red ``[255, 0, 0]`` for
    FP, and blue ``[0, 100, 255]`` for FN.

    Args:
        gray: 2D uint8 grayscale image in ``[0, 255]``.
        pred: 2D predicted foreground mask (bool or binary).
        gt: 2D ground-truth foreground mask (bool or binary).

    Returns:
        3D uint8 RGB overlay image of shape ``(H, W, 3)`` in ``[0, 255]``.
    """

    pred = pred.astype(bool)
    gt = gt.astype(bool)

    overlay = cv2.cvtColor(
        gray,
        cv2.COLOR_GRAY2RGB
    ).astype(np.float32)

    regions = [

        (pred & gt, [0, 255, 0]),

        (pred & ~gt, [255, 0, 0]),

        (~pred & gt, [0, 100, 255])

    ]

    for region, color in regions:

        overlay[region] = (

            0.35 * overlay[region]

            + 0.65 * np.array(color)

        )

    return np.clip(
        overlay,
        0,
        255
    ).astype(np.uint8)


def optimized_pipeline_comparison(
    rgb,
    gray,
    gt
):
    """Plot original RGB, GT, prediction mask, and error overlay for Pipelines A/B/C.

    Args:
        rgb: 3D uint8 RGB tissue image of shape ``(H, W, 3)`` in ``[0, 255]``.
        gray: 2D uint8 grayscale image in ``[0, 255]``.
        gt: 2D boolean ground-truth nuclei mask.
    """

    fig, axes = plt.subplots(
        3,
        4,
        figsize=(17, 13)
    )

    for index, name in enumerate("ABC"):

        stages, measurements = run(
            gray,
            name
        )

        pred = stages["mask"]

        score_iou = iou(pred, gt)

        score_dice = dice(pred, gt)

        overlay = error_overlay(
            gray,
            pred,
            gt
        )

        panels = [

            ("Original", rgb),

            ("Ground Truth", gt),

            (
                f"Pipeline {name}\n"
                f"IoU={score_iou:.4f}, "
                f"Dice={score_dice:.4f}",
                pred
            ),

            ("Error Overlay", overlay)

        ]

        for ax, (title, image) in zip(
            axes[index],
            panels
        ):

            if image.ndim == 2:

                ax.imshow(
                    image,
                    cmap="gray",
                    vmin=0,
                    vmax=1 if image.dtype == bool else 255
                )

            else:

                ax.imshow(image)

            ax.set_title(title)

            ax.axis("off")

    fig.suptitle(
        "Optimized Pipelines A, B and C\n"
        "Green: TP | Red: FP | Blue: FN",
        fontsize=16
    )

    save_figure(
        fig,
        "19_optimized_pipelines_comparison.png"
    )


# ==========================================
# 6. INITIAL VS OPTIMIZED PERFORMANCE
# ==========================================

def pipeline_metrics_chart():
    """Plot grouped bar chart of initial vs. optimized dev mean IoU (%) per pipeline."""

    with open(
        EXP / "optimized_pipelines_summary.csv",
        newline="",
        encoding="utf-8-sig"
    ) as f:

        rows = list(csv.DictReader(f))

    rows.sort(
        key=lambda r: r["pipeline"]
    )

    names = [
        r["pipeline"]
        for r in rows
    ]

    initial = [

        100 * float(r["initial_iou"])

        for r in rows

    ]

    optimized = [

        100 * float(r["optimized_iou"])

        for r in rows

    ]

    x = np.arange(len(names))

    width = 0.35

    fig, ax = plt.subplots(
        figsize=(10, 6)
    )

    bars1 = ax.bar(
        x - width / 2,
        initial,
        width,
        label="Initial"
    )

    bars2 = ax.bar(
        x + width / 2,
        optimized,
        width,
        label="Optimized"
    )

    ax.bar_label(
        bars1,
        fmt="%.2f%%"
    )

    ax.bar_label(
        bars2,
        fmt="%.2f%%"
    )

    ax.set_xticks(
        x,
        [f"Pipeline {n}" for n in names]
    )

    ax.set_ylabel("Mean IoU (%)")

    ax.set_ylim(0, 100)

    ax.set_title(
        "Initial vs Optimized Development Performance"
    )

    ax.legend()

    ax.grid(
        axis="y",
        alpha=0.3
    )

    save_figure(
        fig,
        "20_pipeline_optimization_results.png"
    )


# ==========================================
# MAIN
# ==========================================

def main():
    """Verify the dev split and generate all eight extended visualization figures."""

    pairs = discover_pairs("data/raw")

    if len(pairs) != 665:
        raise ValueError("Dataset size mismatch")

    dev, _ = split_dev_test(pairs)

    with open(
        EXP / "baselines_dev.csv",
        newline="",
        encoding="utf-8-sig"
    ) as f:

        expected = {

            (r["organ"], r["image"])

            for r in csv.DictReader(f)

        }

    actual = {

        (r["organ"], r["image"].name)

        for r in dev

    }

    if len(dev) != 463 or actual != expected:
        raise ValueError(
            "Development split mismatch"
        )

    selected = next(

        (

            r for r in dev

            if r["image"].name
            == "human_jejunum_02.png"

        ),

        None

    )

    if selected is None:
        raise ValueError(
            "Selected development image not found"
        )

    gray = load_image(
        selected["image"],
        "gray"
    )

    gt = load_mask(
        selected["mask"]
    ).astype(bool)

    rgb = load_image(selected["image"], "rgb")

    print("Development split verified.")
    print("Development images:", len(dev))
    print("Selected image:", selected["image"])
    print("Test set will not be processed.\n")

    histogram_comparison(gray)

    frequency_comparison(gray)

    restoration_comparison(gray)

    restoration_charts()

    optimized_pipeline_comparison(
        rgb,
        gray,
        gt
    )

    pipeline_metrics_chart()

    print("\n8 EXTENDED FIGURES GENERATED")

    print("Output folder:", OUT)

    print("EXTENDED VISUALIZATIONS COMPLETED")


if __name__ == "__main__":
    main()
