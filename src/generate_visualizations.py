"""Generate the 12 core development-set visualization figures."""

from pathlib import Path
import csv
import cv2
import numpy as np

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt

from src.data import (
    discover_pairs,
    split_dev_test,
    load_image,
    load_mask
)

from src.metrics import iou, dice, mse, psnr_from_mse
from src.data import add_noise

from src.enhancement import (
    negative,
    gamma,
    stretch,
    equalize
)

from src.frequency import spectrum
from src.run_stage_comparisons import log_transform
from src.run_smoothing_comparison import smooth
from src.run_sharpening_comparison import sharpen
from src.run_frequency_comparison import frequency_filter
from src.run_edge_comparison import detect_edges
from src.run_threshold_comparison import apply_threshold
from src.run_morphology_comparison import apply_morphology


OUT = Path("results/visualizations")
OUT.mkdir(parents=True, exist_ok=True)

DPI = 180
SEED = 42


# =====================================
# SAVE IMAGE PANELS
# =====================================

def save_panel(filename, title, panels, cols=3):
    """Arrange image/mask panels in a grid, save PNG to ``OUT``, and close figure.

    Boolean 2D masks use grayscale range ``[0, 1]``; uint8 2D images use
    ``[0, 255]``; other 2D arrays auto-scale; 3D arrays render as RGB.

    Args:
        filename: Output PNG filename relative to ``results/visualizations``.
        title: Figure suptitle string.
        panels: Sequence of ``(label, image_array)`` tuples.
        cols: Maximum number of columns in the subplot grid.
    """

    rows = int(np.ceil(len(panels) / cols))

    fig, axes = plt.subplots(
        rows,
        cols,
        figsize=(4 * cols, 4 * rows),
        squeeze=False
    )

    for ax in axes.ravel():
        ax.axis("off")

    for ax, (label, image) in zip(
        axes.ravel(), panels
    ):

        image = np.asarray(image)

        if image.ndim == 2:

            if image.dtype == bool:
                ax.imshow(
                    image,
                    cmap="gray",
                    vmin=0,
                    vmax=1
                )

            elif image.dtype == np.uint8:
                ax.imshow(
                    image,
                    cmap="gray",
                    vmin=0,
                    vmax=255
                )

            else:
                ax.imshow(image, cmap="gray")

        else:
            ax.imshow(image)

        ax.set_title(label, fontsize=10)
        ax.axis("off")

    fig.suptitle(
        title,
        fontsize=15,
        fontweight="bold"
    )

    fig.tight_layout(
        rect=[0, 0, 1, 0.95]
    )

    path = OUT / filename

    fig.savefig(
        path,
        dpi=DPI,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("Saved:", path)


# =====================================
# BEST DEVELOPMENT PIPELINE
# =====================================

def best_pipeline(gray):
    """Run the pre-optimization best stage-by-stage development pipeline.

    Applies log transform, ideal low-pass DFT filter (``D0=60``), Sobel
    sharpening (strength=1.0), Otsu thresholding, and 5x5 elliptical erosion.

    Args:
        gray: 2D uint8 grayscale image in ``[0, 255]``.

    Returns:
        Dict of intermediate uint8/bool stage arrays: ``gray``, ``enhanced``,
        ``filtered``, ``sharpened``, ``segmented``, and ``mask``.
    """

    enhanced = log_transform(gray)

    filtered = frequency_filter(
        enhanced,
        "ideal",
        60,
        "lowpass"
    )

    sharpened = sharpen(
        filtered,
        "sobel",
        1.0
    )

    segmented = apply_threshold(
        sharpened,
        "otsu"
    )

    final_mask = apply_morphology(
        segmented,
        "erosion",
        size=5,
        shape="ellipse"
    )

    return {
        "gray": gray,
        "enhanced": enhanced,
        "filtered": filtered,
        "sharpened": sharpened,
        "segmented": segmented,
        "mask": final_mask
    }


# =====================================
# SEGMENTATION ERROR OVERLAY
# =====================================

def error_overlay(gray, prediction, gt):
    """Blend RGB TP/FP/FN error colors onto a grayscale image converted to RGB.

    Uses alpha=0.65 with green ``[0, 255, 0]`` for TP, red ``[255, 0, 0]`` for
    FP, and blue ``[0, 100, 255]`` for FN.

    Args:
        gray: 2D uint8 grayscale image in ``[0, 255]``.
        prediction: 2D predicted foreground mask (bool or binary).
        gt: 2D ground-truth foreground mask (bool or binary).

    Returns:
        3D uint8 RGB overlay image of shape ``(H, W, 3)`` clipped to ``[0, 255]``.
    """

    prediction = np.asarray(
        prediction, dtype=bool
    )

    gt = np.asarray(gt, dtype=bool)

    rgb = cv2.cvtColor(
        gray,
        cv2.COLOR_GRAY2RGB
    ).astype(float)

    tp = prediction & gt
    fp = prediction & ~gt
    fn = ~prediction & gt

    alpha = 0.65

    for region, color in [
        (tp, [0, 255, 0]),
        (fp, [255, 0, 0]),
        (fn, [0, 100, 255])
    ]:

        rgb[region] = (
            (1 - alpha) * rgb[region]
            + alpha * np.array(color)
        )

    return np.clip(
        rgb, 0, 255
    ).astype(np.uint8)


# =====================================
# FIGURE 1: ENHANCEMENT
# =====================================

def figure_enhancement(gray):
    """Save panel comparing seven intensity enhancement methods on ``gray``."""

    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    ).apply(gray)

    save_panel(
        "01_enhancement.png",
        "Intensity Transformation Comparison",
        [
            ("Original grayscale", gray),
            ("Negative", negative(gray)),
            ("Log transformation", log_transform(gray)),
            ("Gamma = 0.7", gamma(gray, 0.7)),
            ("Contrast stretching", stretch(gray)),
            ("Histogram equalization", equalize(gray)),
            ("CLAHE", clahe)
        ]
    )


# =====================================
# FIGURE 2: SMOOTHING
# =====================================

def figure_smoothing(gray):
    """Save panel comparing mean, Gaussian, and median smoothing (3/5/7) on log input."""

    enhanced = log_transform(gray)

    panels = [
        ("Log enhanced - no smoothing", enhanced)
    ]

    for method in [
        "mean",
        "gaussian",
        "median"
    ]:

        for size in [3, 5, 7]:

            result = smooth(
                enhanced,
                method,
                size
            )

            panels.append(
                (
                    f"{method.title()} {size}x{size}",
                    result
                )
            )

    save_panel(
        "02_smoothing.png",
        "Spatial Smoothing Comparison",
        panels,
        cols=4
    )


# =====================================
# FIGURE 3: SHARPENING
# =====================================

def figure_sharpening(gray):
    """Save panel comparing Laplacian and Sobel sharpening strengths on log input."""

    enhanced = log_transform(gray)

    panels = [
        ("No sharpening", enhanced)
    ]

    for method in [
        "laplacian",
        "sobel"
    ]:

        for strength in [
            0.25, 0.5, 1.0
        ]:

            result = sharpen(
                enhanced,
                method,
                strength
            )

            panels.append(
                (
                    f"{method.title()} - {strength}",
                    result
                )
            )

    save_panel(
        "03_sharpening.png",
        "Sharpening Comparison",
        panels
    )


# =====================================
# FIGURE 4: NOISE AND RESTORATION
# =====================================

def figure_restoration(gray):
    """Save panel restoring Gaussian (sigma=20) and salt-and-pepper (5%) noise."""

    gaussian_noisy = add_noise(
        gray, "gaussian", 20, SEED
    )

    sp_noisy = add_noise(
        gray, "salt_pepper", 0.05, SEED
    )

    panels = [
        ("Original image", gray),
        ("Gaussian noise - sigma 20", gaussian_noisy),
        ("Salt and pepper - 5%", sp_noisy)
    ]

    for label, noisy in [
        ("Gaussian", gaussian_noisy),
        ("Salt and pepper", sp_noisy)
    ]:

        for method in [
            "mean",
            "gaussian",
            "median"
        ]:

            restored = smooth(
                noisy,
                method,
                3
            )

            mse_value = mse(gray, restored)

            psnr_value = psnr_from_mse(mse_value)

            panels.append(
                (
                    f"{label}: {method}\n"
                    f"PSNR = {psnr_value:.2f} dB",
                    restored
                )
            )

    save_panel(
        "04_restoration.png",
        "Noise and Image Restoration",
        panels
    )


# =====================================
# FIGURE 5: FREQUENCY DOMAIN
# =====================================

def figure_frequency(gray):
    """Save panel showing Fourier spectrum and ideal/Butterworth/Gaussian filters."""

    enhanced = log_transform(gray)

    panels = [
        ("Log enhanced", enhanced),
        ("Centered Fourier spectrum", spectrum(enhanced))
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

            for cutoff in [10, 30, 60]:

                result = frequency_filter(
                    enhanced,
                    method,
                    cutoff,
                    mode
                )

                panels.append(
                    (
                        f"{method.title()} {mode}\n"
                        f"D0 = {cutoff}",
                        result
                    )
                )

    save_panel(
        "05_frequency.png",
        "Frequency Domain Filtering",
        panels,
        cols=4
    )


# =====================================
# FIGURE 6: EDGE DETECTION
# =====================================

def figure_edges(gray):
    """Save panel comparing Roberts, Prewitt, Sobel, Laplacian, and LoG edge maps."""

    enhanced = log_transform(gray)

    filtered = frequency_filter(
        enhanced,
        "ideal",
        60,
        "lowpass"
    )

    panels = [
        ("Preprocessed image", filtered)
    ]

    for method in [
        "roberts",
        "prewitt",
        "sobel",
        "laplacian",
        "log"
    ]:

        edges = detect_edges(
            filtered,
            method
        )

        panels.append(
            (method.upper(), edges)
        )

    save_panel(
        "06_edges.png",
        "Edge Detection Comparison",
        panels
    )


# =====================================
# FIGURE 7: THRESHOLDING
# =====================================

def figure_thresholding(gray, gt):
    """Save panel comparing Otsu, fixed global, and adaptive thresholding masks."""

    stages = best_pipeline(gray)

    image = stages["sharpened"]

    panels = [
        ("Preprocessed image", image),
        ("Ground truth", gt)
    ]

    configurations = [
        ("otsu", {}),
        ("global_fixed", {"threshold": 190}),
        (
            "adaptive_mean",
            {"block_size": 55, "offset": 5}
        ),
        (
            "adaptive_gaussian",
            {"block_size": 55, "offset": 2}
        )
    ]

    for method, params in configurations:

        mask = apply_threshold(
            image,
            method,
            **params
        )

        score = iou(mask, gt)

        panels.append(
            (
                f"{method}\n"
                f"Raw mask IoU = {score:.3f}",
                mask
            )
        )

    save_panel(
        "07_thresholding.png",
        "Thresholding Comparison",
        panels
    )


# =====================================
# FIGURE 8: MORPHOLOGY
# =====================================

def figure_morphology(gray, gt):
    """Save panel comparing eight morphological post-processing ops with IoU labels."""

    stages = best_pipeline(gray)

    mask = stages["segmented"]

    panels = [
        ("Initial Otsu mask", mask),
        ("Ground truth", gt)
    ]

    for method in [
        "erosion",
        "dilation",
        "opening",
        "closing",
        "open_close",
        "close_open",
        "fill_holes",
        "remove_small_objects"
    ]:

        result = apply_morphology(
            mask,
            method,
            size=5,
            shape="ellipse",
            min_area=100
        )

        score = iou(result, gt)

        panels.append(
            (
                f"{method}\n"
                f"IoU = {score:.3f}",
                result
            )
        )

    save_panel(
        "08_morphology.png",
        "Morphological Processing",
        panels,
        cols=4
    )


# =====================================
# FIGURE 9: COMPLETE PIPELINE
# =====================================

def figure_pipeline(original, gray, gt):
    """Save step-by-step stage panel for the stage-wise best development pipeline."""

    stages = best_pipeline(gray)

    prediction = stages["mask"]

    score = iou(prediction, gt)
    dice_score = dice(prediction, gt)

    overlay = error_overlay(
        gray,
        prediction,
        gt
    )

    save_panel(
        "09_complete_pipeline.png",
        "Best Development Pipeline",
        [
            ("Original image", original),
            ("Grayscale", stages["gray"]),
            ("Log transformation", stages["enhanced"]),
            ("Ideal LPF - D0 = 60", stages["filtered"]),
            ("Sobel sharpening", stages["sharpened"]),
            ("Otsu thresholding", stages["segmented"]),
            ("Erosion - ellipse 5x5", prediction),
            ("Ground truth", gt),
            (
                f"Error overlay\n"
                f"IoU = {score:.3f}, "
                f"Dice = {dice_score:.3f}",
                overlay
            )
        ]
    )


# =====================================
# FIGURE 10: PREDICTION COMPARISON
# =====================================

def figure_prediction(original, gray, gt):
    """Save 2x2 comparison of original RGB, GT, predicted mask, and error overlay."""

    prediction = best_pipeline(gray)["mask"]

    save_panel(
        "10_prediction_vs_ground_truth.png",
        "Prediction vs Ground Truth",
        [
            ("Original image", original),
            ("Ground truth", gt),
            ("Predicted mask", prediction),
            (
                "Green: TP | Red: FP | Blue: FN",
                error_overlay(gray, prediction, gt)
            )
        ],
        cols=2
    )


# =====================================
# FIGURE 11: BEST / MEDIAN / WORST
# =====================================

def figure_cases(dev):
    """Evaluate all 463 dev images and save best, median-ranked, and worst panels.

    Also writes per-image scores to
    ``results/visualizations/development_case_scores.csv``.

    Args:
        dev: List of development record dicts ``{organ, image, mask}``.

    Returns:
        Tuple ``(mean_iou, mean_dice)`` across the development split (float).
    """

    scores = []

    print("\nEvaluating development cases...")

    for index, record in enumerate(dev):

        gray = load_image(
            record["image"],
            "gray"
        )

        gt = load_mask(record["mask"])

        prediction = best_pipeline(gray)["mask"]

        scores.append({
            "record": record,
            "iou": float(iou(prediction, gt)),
            "dice": float(dice(prediction, gt))
        })

        if (index + 1) % 100 == 0:
            print(
                f"Processed {index + 1}/{len(dev)}"
            )

    scores.sort(key=lambda item: item["iou"])

    mean_iou = np.mean(
        [item["iou"] for item in scores]
    )

    mean_dice = np.mean(
        [item["dice"] for item in scores]
    )

    print(f"Mean IoU: {mean_iou:.6f}")
    print(f"Mean Dice: {mean_dice:.6f}")

    expected_iou = 0.4446193479999384

    if not np.isclose(
        mean_iou,
        expected_iou,
        atol=1e-6,
        rtol=0
    ):

        print(
            "WARNING: IoU differs from "
            "the previous morphology experiment."
        )

    selected = [
        ("Best", scores[-1]),
        ("Median-ranked", scores[len(scores) // 2]),
        ("Worst", scores[0])
    ]

    panels = []

    for label, item in selected:

        record = item["record"]

        gray = load_image(
            record["image"],
            "gray"
        )

        gt = load_mask(record["mask"])

        prediction = best_pipeline(gray)["mask"]

        panels.extend([
            (
                f"{label} case\n"
                f"{record['organ']}",
                gray
            ),
            ("Ground truth", gt),
            (
                f"Prediction\n"
                f"IoU = {item['iou']:.3f}",
                prediction
            ),
            (
                "Error overlay",
                error_overlay(gray, prediction, gt)
            )
        ])

    save_panel(
        "11_best_median_worst.png",
        "Development Set Case Analysis",
        panels,
        cols=4
    )

    with open(
        OUT / "development_case_scores.csv",
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            "organ",
            "image",
            "iou",
            "dice"
        ])

        for item in scores:

            record = item["record"]

            writer.writerow([
                record["organ"],
                Path(record["image"]).name,
                item["iou"],
                item["dice"]
            ])

    return mean_iou, mean_dice


# =====================================
# FIGURE 12: QUANTITATIVE RESULTS
# =====================================

def figure_quantitative(mean_iou):
    """Save bar chart of cumulative dev mean IoU (%) across progressive stages.

    Args:
        mean_iou: Mean development IoU (``[0.0, 1.0]``) after morphology stage.
    """

    labels = [
        "Baseline",
        "Log enhancement",
        "Sobel sharpening",
        "Frequency filtering",
        "Morphology"
    ]

    values = [
        0.3496,
        0.41115245414950885,
        0.42717013024013045,
        0.4341219792843268,
        mean_iou
    ]

    fig, ax = plt.subplots(
        figsize=(11, 6)
    )

    bars = ax.bar(
        labels,
        np.array(values) * 100
    )

    ax.set_title(
        "Development IoU Improvement",
        fontsize=15,
        fontweight="bold"
    )

    ax.set_ylabel("Mean IoU (%)")
    ax.set_ylim(0, 100)

    ax.grid(
        axis="y",
        alpha=0.25
    )

    ax.bar_label(
        bars,
        fmt="%.2f%%",
        padding=4
    )

    plt.xticks(
        rotation=15,
        ha="right"
    )

    fig.tight_layout()

    fig.savefig(
        OUT / "12_quantitative_results.png",
        dpi=DPI,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("Saved: 12_quantitative_results.png")


# =====================================
# MAIN
# =====================================

def main():
    """Verify dev split, select a seeded image, and generate all 12 core figures."""

    pairs = discover_pairs("data/raw")

    dev, _ = split_dev_test(pairs)

    assert len(pairs) == 665
    assert len(dev) == 463

    with open(
        "experiments/baselines_dev.csv",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        expected = {
            (row["organ"], row["image"])
            for row in csv.DictReader(file)
        }

    actual = {
        (
            row["organ"],
            Path(row["image"]).name
        )
        for row in dev
    }

    assert actual == expected, (
        "Development split does not match baseline."
    )

    print("Development images:", len(dev))
    print("Development split verified.")
    print("Test images will not be processed.")

    ordered = sorted(
        dev,
        key=lambda row: (
            row["organ"],
            str(row["image"])
        )
    )

    rng = np.random.default_rng(SEED)

    index = int(
        rng.integers(0, len(ordered))
    )

    record = ordered[index]

    gray = load_image(
        record["image"],
        "gray"
    )

    gt = load_mask(record["mask"])

    original = load_image(record["image"], "rgb")

    print("\nSelected image:", record["image"])
    print("Organ:", record["organ"])

    with open(
        OUT / "selected_image.txt",
        "w",
        encoding="utf-8"
    ) as file:

        file.write(
            f"Image: {record['image']}\n"
            f"Organ: {record['organ']}\n"
            f"Seed: {SEED}\n"
            "Split: development\n"
        )

    figure_enhancement(gray)
    figure_smoothing(gray)
    figure_sharpening(gray)
    figure_restoration(gray)
    figure_frequency(gray)
    figure_edges(gray)
    figure_thresholding(gray, gt)
    figure_morphology(gray, gt)
    figure_pipeline(original, gray, gt)
    figure_prediction(original, gray, gt)

    mean_iou, mean_dice = figure_cases(dev)

    figure_quantitative(mean_iou)

    print("\n" + "=" * 50)
    print("VISUALIZATION GENERATION COMPLETED")
    print("=" * 50)

    print("Figures generated:", 12)
    print("Development images:", len(dev))
    print(f"Mean IoU: {mean_iou:.6f}")
    print(f"Mean Dice: {mean_dice:.6f}")
    print("Output folder:", OUT)


if __name__ == "__main__":
    main()
