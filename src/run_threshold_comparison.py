"""Compare fixed global, Otsu, and adaptive thresholding methods on the dev split."""

import csv
import json
import time
import cv2
import numpy as np

from datetime import date
from pathlib import Path
from uuid import uuid4

from src.data import discover_pairs, split_dev_test
from src.data import load_image, load_mask
from src.metrics import iou, dice

from src.run_stage_comparisons import log_transform
from src.run_frequency_comparison import frequency_filter
from src.run_sharpening_comparison import sharpen


SEED = 42


def preprocess(image):
    """Apply log transform, ideal low-pass DFT (D0=60), and Sobel sharpening (1.0).

    Args:
        image: 2D uint8 grayscale image with intensities in ``[0, 255]``.

    Returns:
        2D uint8 preprocessed grayscale image in ``[0, 255]``.
    """

    enhanced = log_transform(image)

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

    return sharpened


def apply_threshold(
    image,
    method,
    threshold=0,
    block_size=35,
    offset=5
):
    """Segment dark nuclei foreground using inverse global, Otsu, or adaptive threshold.

    Args:
        image: 2D uint8 grayscale image with intensities in ``[0, 255]``.
        method: ``'global_fixed'``, ``'otsu'``, ``'adaptive_mean'``, or
            ``'adaptive_gaussian'``.
        threshold: Cutoff intensity for ``'global_fixed'``.
        block_size: Odd local neighborhood size for adaptive methods.
        offset: Constant subtracted from the local mean/weighted mean.

    Returns:
        2D boolean foreground mask (``True`` = dark nuclei foreground).

    Raises:
        ValueError: If ``method`` is not recognized.
    """

    if method == "global_fixed":

        _, binary = cv2.threshold(
            image,
            threshold,
            255,
            cv2.THRESH_BINARY_INV
        )

    elif method == "otsu":

        _, binary = cv2.threshold(
            image,
            0,
            255,
            cv2.THRESH_BINARY_INV
            + cv2.THRESH_OTSU
        )

    elif method == "adaptive_mean":

        binary = cv2.adaptiveThreshold(
            image,
            255,
            cv2.ADAPTIVE_THRESH_MEAN_C,
            cv2.THRESH_BINARY_INV,
            block_size,
            offset
        )

    elif method == "adaptive_gaussian":

        binary = cv2.adaptiveThreshold(
            image,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV,
            block_size,
            offset
        )

    else:
        raise ValueError(method)

    return binary > 0


def postprocess(mask):
    """Apply a single 3x3 square morphological opening to a binary mask.

    Uses OpenCV default border handling.

    Args:
        mask: 2D binary/boolean foreground mask.

    Returns:
        2D boolean opened mask.
    """

    kernel = np.ones(
        (3, 3), dtype=np.uint8
    )

    opened = cv2.morphologyEx(
        mask.astype(np.uint8),
        cv2.MORPH_OPEN,
        kernel
    )

    return opened > 0


def main():
    """Benchmark global, Otsu, and adaptive thresholding configurations on dev."""

    pairs = discover_pairs("data/raw")
    dev, _ = split_dev_test(pairs)

    with open(
        "experiments/baselines_dev.csv",
        newline=""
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
        raise ValueError("Development split mismatch")

    configurations = []

    configurations.append(
        ("otsu", 0, 0, 0)
    )

    for threshold in [100, 130, 160, 190, 220]:

        configurations.append(
            ("global_fixed", threshold, 0, 0)
        )

    for method in [
        "adaptive_mean",
        "adaptive_gaussian"
    ]:

        for block_size in [15, 35, 55]:

            for offset in [2, 5, 10]:

                configurations.append(
                    (
                        method,
                        0,
                        block_size,
                        offset
                    )
                )

    results = []

    Path("experiments").mkdir(exist_ok=True)

    print("Development images:", len(dev))
    print("Configurations:", len(configurations))
    print("Starting threshold comparisons...\n")

    for method, threshold, block_size, offset in configurations:

        run_id = uuid4().hex[:12]

        iou_scores = []
        dice_scores = []
        details = []

        elapsed = 0

        for pair in dev:

            gray = load_image(
                pair["image"], "gray"
            )

            gt = load_mask(pair["mask"])

            start = time.perf_counter()

            processed = preprocess(gray)

            binary = apply_threshold(
                processed,
                method,
                threshold,
                block_size,
                offset
            )

            pred = postprocess(binary)

            duration = (
                time.perf_counter() - start
            )

            elapsed += duration

            iou_value = iou(pred, gt)
            dice_value = dice(pred, gt)

            iou_scores.append(iou_value)
            dice_scores.append(dice_value)

            details.append([
                pair["organ"],
                pair["image"].name,
                iou_value,
                dice_value,
                duration
            ])

        mean_iou = float(np.mean(iou_scores))
        std_iou = float(np.std(iou_scores))
        mean_dice = float(np.mean(dice_scores))

        results.append([
            run_id,
            method,
            threshold,
            block_size,
            offset,
            mean_iou,
            std_iou,
            mean_dice,
            elapsed / len(dev),
            len(dev)
        ])

        with open(
            f"experiments/{run_id}_dev.csv",
            "w", newline=""
        ) as f:

            writer = csv.writer(f)

            writer.writerow([
                "organ",
                "image",
                "iou",
                "dice",
                "sec"
            ])

            writer.writerows(details)

        params = {
            "enhancement": "log",
            "frequency_filter": "ideal_lowpass",
            "cutoff": 60,
            "sharpening": "sobel",
            "strength": 1.0,
            "threshold_method": method,
            "threshold": (
                threshold
                if method == "global_fixed"
                else None
            ),
            "block_size": (
                block_size
                if method.startswith("adaptive")
                else None
            ),
            "offset": (
                offset
                if method.startswith("adaptive")
                else None
            ),
            "polarity": "dark_foreground",
            "opening": 3,
            "kernel_shape": "square"
        }

        with open(
            "experiments/experiment_log.csv",
            "a", newline=""
        ) as f:

            csv.writer(f).writerow([
                run_id,
                date.today(),
                "Donia",
                "threshold_study",
                "thresholding",
                method,
                json.dumps(params),
                SEED,
                elapsed,
                mean_iou
            ])

        print(
            f"{method:20s} | "
            f"T: {threshold:3d} | "
            f"Block: {block_size:2d} | "
            f"C: {offset:2d} | "
            f"IoU: {mean_iou:.4f} | "
            f"STD: {std_iou:.4f} | "
            f"Dice: {mean_dice:.4f}",
            flush=True
        )

        if method == "otsu":

            reference = 0.4341219792843268

            if not np.isclose(
                mean_iou,
                reference,
                atol=1e-6,
                rtol=0
            ):

                raise RuntimeError(
                    "Otsu baseline mismatch. "
                    f"Expected {reference}, "
                    f"got {mean_iou}"
                )

    results.sort(
        key=lambda r: r[5],
        reverse=True
    )

    with open(
        "experiments/threshold_comparison.csv",
        "w", newline=""
    ) as f:

        writer = csv.writer(f)

        writer.writerow([
            "run_id",
            "method",
            "threshold",
            "block_size",
            "offset",
            "mean_iou",
            "std_iou",
            "mean_dice",
            "mean_time_sec",
            "n_images"
        ])

        writer.writerows(results)

    print("\nBEST CONFIGURATION PER METHOD:")

    for method in [
        "global_fixed",
        "otsu",
        "adaptive_mean",
        "adaptive_gaussian"
    ]:

        group = [
            r for r in results
            if r[1] == method
        ]

        best = max(
            group,
            key=lambda r: r[5]
        )

        print(
            f"{method:20s} | "
            f"T: {best[2]} | "
            f"Block: {best[3]} | "
            f"C: {best[4]} | "
            f"IoU: {best[5]:.4f}"
        )

    best = results[0]

    print("\nBEST THRESHOLD CONFIGURATION:")
    print("Method:", best[1])
    print("Threshold:", best[2])
    print("Block size:", best[3])
    print("Offset:", best[4])
    print("Mean IoU:", best[5])
    print("Mean Dice:", best[7])

    print("\nExperiment completed successfully.")


if __name__ == "__main__":
    main()
