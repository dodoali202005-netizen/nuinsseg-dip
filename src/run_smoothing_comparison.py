"""Compare mean, Gaussian, and median spatial smoothing filters on the dev split."""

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

from src.run_stage_comparisons import log_transform, segment


def smooth(image, method, size):
    """Apply spatial mean, Gaussian, or median smoothing with a square kernel.

    Uses ``cv2.BORDER_REPLICATE`` for ``'mean'`` and ``'gaussian'``
    (``sigmaX=0``); ``'median'`` uses OpenCV ``cv2.medianBlur``.

    Args:
        image: 2D uint8 grayscale image with intensities in ``[0, 255]``.
        method: ``'none'``, ``'mean'``, ``'gaussian'``, or ``'median'``.
        size: Positive odd kernel side length in pixels (ignored for ``'none'``).

    Returns:
        2D uint8 smoothed image of the same shape as ``image``.

    Raises:
        ValueError: If ``method`` is not recognized.
    """

    if method == "none":
        return image.copy()

    if method == "mean":
        return cv2.blur(
            image,
            (size, size),
            borderType=cv2.BORDER_REPLICATE
        )

    if method == "gaussian":
        return cv2.GaussianBlur(
            image,
            (size, size),
            sigmaX=0,
            borderType=cv2.BORDER_REPLICATE
        )

    if method == "median":
        return cv2.medianBlur(image, size)

    raise ValueError(method)


def main():
    """Benchmark mean, Gaussian, and median filters (sizes 3/5/7) on dev."""

    pairs = discover_pairs("data/raw")
    dev, _ = split_dev_test(pairs)

    with open("experiments/baselines_dev.csv", newline="") as f:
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

    configurations = [("none", 0)]

    for method in ["mean", "gaussian", "median"]:
        for size in [3, 5, 7]:
            configurations.append((method, size))

    results = []

    Path("experiments").mkdir(exist_ok=True)

    print("Development images:", len(dev))
    print("Configurations:", len(configurations))
    print("Starting smoothing comparisons...\n")

    for method, size in configurations:

        run_id = uuid4().hex[:12]

        scores = []
        dice_scores = []
        details = []
        elapsed = 0

        for pair in dev:

            gray = load_image(pair["image"], "gray")
            gt = load_mask(pair["mask"])

            start = time.perf_counter()

            enhanced = log_transform(gray)
            filtered = smooth(enhanced, method, size)
            pred = segment(filtered, "log")

            duration = time.perf_counter() - start
            elapsed += duration

            score = iou(pred, gt)
            dscore = dice(pred, gt)

            scores.append(score)
            dice_scores.append(dscore)

            details.append([
                pair["organ"],
                pair["image"].name,
                score,
                dscore,
                duration
            ])

        mean_iou = float(np.mean(scores))
        std_iou = float(np.std(scores))
        mean_dice = float(np.mean(dice_scores))

        results.append([
            run_id,
            method,
            size,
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
                "organ", "image", "iou", "dice", "sec"
            ])

            writer.writerows(details)

        params = {
            "enhancement": "log",
            "filter": method,
            "kernel_size": size,
            "border": "replicate",
            "threshold": "otsu",
            "opening": 3
        }

        with open(
            "experiments/experiment_log.csv",
            "a", newline=""
        ) as f:

            csv.writer(f).writerow([
                run_id,
                date.today(),
                "Yosef Helmy",
                "smoothing_study",
                "smoothing",
                method,
                json.dumps(params),
                42,
                elapsed,
                mean_iou
            ])

        print(
            f"{method:10s} | "
            f"Kernel: {size} | "
            f"IoU: {mean_iou:.4f} | "
            f"STD: {std_iou:.4f} | "
            f"Dice: {mean_dice:.4f}",
            flush=True
        )

    results.sort(key=lambda r: r[3], reverse=True)

    with open(
        "experiments/smoothing_comparison.csv",
        "w", newline=""
    ) as f:

        writer = csv.writer(f)

        writer.writerow([
            "run_id",
            "method",
            "kernel_size",
            "mean_iou",
            "std_iou",
            "mean_dice",
            "mean_time_sec",
            "n_images"
        ])

        writer.writerows(results)

    print("\nBEST SMOOTHING CONFIGURATION:")
    print("Method:", results[0][1])
    print("Kernel size:", results[0][2])
    print("Mean IoU:", results[0][3])

    print("\nExperiment completed successfully.")


if __name__ == "__main__":
    main()
