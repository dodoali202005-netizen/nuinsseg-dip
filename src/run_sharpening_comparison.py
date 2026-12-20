"""Compare Laplacian and Sobel sharpening methods on the development split."""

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


def sharpen(image, method, strength):
    """Apply Laplacian or scaled Sobel sharpening with replicate border padding.

    Uses ``cv2.CV_32F`` and ``cv2.BORDER_REPLICATE``. For ``'sobel'``, uses
    ``ksize=3`` and ``scale=0.25`` before computing gradient magnitude and
    subtracting ``strength * magnitude`` from the input.

    Args:
        image: 2D uint8 grayscale image with intensities in ``[0, 255]``.
        method: ``'none'``, ``'laplacian'``, or ``'sobel'``.
        strength: Non-negative scalar multiplier on the sharpening term.

    Returns:
        2D uint8 sharpened image clipped and rounded to ``[0, 255]``.

    Raises:
        ValueError: If ``method`` is not recognized.
    """

    if method == "none":
        return image.copy()

    img = image.astype(np.float32)

    if method == "laplacian":

        lap = cv2.Laplacian(
            img,
            cv2.CV_32F,
            ksize=1,
            borderType=cv2.BORDER_REPLICATE
        )

        result = img - strength * lap

    elif method == "sobel":

        gx = cv2.Sobel(
            img, cv2.CV_32F,
            1, 0,
            ksize=3,
            scale=0.25,
            borderType=cv2.BORDER_REPLICATE
        )

        gy = cv2.Sobel(
            img, cv2.CV_32F,
            0, 1,
            ksize=3,
            scale=0.25,
            borderType=cv2.BORDER_REPLICATE
        )

        magnitude = cv2.magnitude(gx, gy)

        result = img - strength * magnitude

    else:
        raise ValueError(method)

    return np.rint(
        np.clip(result, 0, 255)
    ).astype(np.uint8)


def main():
    """Benchmark none, Laplacian, and Sobel sharpening strengths on 463 dev images."""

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

    configurations = [("none", 0.0)]

    for method in ["laplacian", "sobel"]:
        for strength in [0.25, 0.5, 1.0]:
            configurations.append((method, strength))

    results = []

    Path("experiments").mkdir(exist_ok=True)

    print("Development images:", len(dev))
    print("Configurations:", len(configurations))
    print("Starting sharpening comparisons...\n")

    for method, strength in configurations:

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

            sharpened = sharpen(
                enhanced,
                method,
                strength
            )

            pred = segment(sharpened, "log")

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
            strength,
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
            "smoothing": "none",
            "sharpening": method,
            "strength": strength,
            "kernel_size": (
                1 if method == "laplacian"
                else 3 if method == "sobel"
                else 0
            ),
            "sobel_scale": (
                0.25 if method == "sobel" else None
            ),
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
                "sharpening_study",
                "sharpening",
                method,
                json.dumps(params),
                42,
                elapsed,
                mean_iou
            ])

        print(
            f"{method:12s} | "
            f"Strength: {strength:.2f} | "
            f"IoU: {mean_iou:.4f} | "
            f"STD: {std_iou:.4f} | "
            f"Dice: {mean_dice:.4f}",
            flush=True
        )

    results.sort(key=lambda r: r[3], reverse=True)

    with open(
        "experiments/sharpening_comparison.csv",
        "w", newline=""
    ) as f:

        writer = csv.writer(f)

        writer.writerow([
            "run_id",
            "method",
            "strength",
            "mean_iou",
            "std_iou",
            "mean_dice",
            "mean_time_sec",
            "n_images"
        ])

        writer.writerows(results)

    print("\nBEST SHARPENING CONFIGURATION:")
    print("Method:", results[0][1])
    print("Strength:", results[0][2])
    print("Mean IoU:", results[0][3])

    print("\nExperiment completed successfully.")


if __name__ == "__main__":
    main()
