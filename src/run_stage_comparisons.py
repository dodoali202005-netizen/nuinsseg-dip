"""Compare intensity enhancement methods on the 463-image development split."""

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
from src.enhancement import negative, gamma, stretch, equalize


def log_transform(x):
    """Apply logarithmic intensity transformation."""
    c = 255 / np.log1p(255)
    return np.rint(c * np.log1p(x.astype(float))).astype(np.uint8)


def enhance(gray, method):
    """Apply the selected enhancement method."""

    if method == "raw":
        return gray.copy()

    if method == "negative":
        return negative(gray)

    if method == "log":
        return log_transform(gray)

    if method == "gamma":
        return gamma(gray, power=0.7)

    if method == "stretch":
        return stretch(gray)

    if method == "equalize":
        return equalize(gray)

    if method == "clahe":
        return cv2.createCLAHE(
            clipLimit=2.0,
            tileGridSize=(8, 8)
        ).apply(gray)

    raise ValueError(method)


def segment(image, method):
    """Apply fixed Otsu thresholding and 3x3 opening."""

    threshold_type = (
        cv2.THRESH_BINARY
        if method == "negative"
        else cv2.THRESH_BINARY_INV
    )

    _, binary = cv2.threshold(
        image, 0, 255,
        threshold_type + cv2.THRESH_OTSU
    )

    kernel = np.ones((3, 3), dtype=np.uint8)

    mask = cv2.morphologyEx(
        binary, cv2.MORPH_OPEN, kernel
    )

    return mask > 0


def main():
    """Benchmark raw and six enhancement transforms with Otsu + 3x3 opening on dev."""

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

    methods = [
        "raw",
        "negative",
        "log",
        "gamma",
        "stretch",
        "equalize",
        "clahe"
    ]

    results = []
    Path("experiments").mkdir(exist_ok=True)

    print("Development images:", len(dev))
    print("Starting enhancement comparisons...")

    for method in methods:

        scores = []
        dice_scores = []
        elapsed = 0
        details = []
        run_id = uuid4().hex[:12]

        for pair in dev:

            gray = load_image(pair["image"], "gray")
            gt = load_mask(pair["mask"])

            start = time.perf_counter()

            enhanced = enhance(gray, method)
            pred = segment(enhanced, method)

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
            "threshold": "otsu",
            "opening": 3,
            "foreground": (
                "bright" if method == "negative" else "dark"
            )
        }

        if method == "gamma":
            params["gamma"] = 0.7

        if method == "clahe":
            params.update({"clip": 2.0, "tile": 8})

        with open(
            "experiments/experiment_log.csv",
            "a", newline=""
        ) as f:

            csv.writer(f).writerow([
                run_id,
                date.today(),
                "Yosef Helmy",
                "enhancement_study",
                "enhancement",
                method,
                json.dumps(params),
                42,
                elapsed,
                mean_iou
            ])

        print(
            f"{method:12s} | "
            f"IoU: {mean_iou:.4f} | "
            f"STD: {std_iou:.4f} | "
            f"Dice: {mean_dice:.4f}",
            flush=True
        )

    results.sort(key=lambda r: r[2], reverse=True)

    with open(
        "experiments/enhancement_comparison.csv",
        "w", newline=""
    ) as f:

        writer = csv.writer(f)

        writer.writerow([
            "run_id",
            "method",
            "mean_iou",
            "std_iou",
            "mean_dice",
            "mean_time_sec",
            "n_images"
        ])

        writer.writerows(results)

    print("\nBEST ENHANCEMENT METHOD:")
    print(results[0][1])
    print("Mean IoU:", results[0][2])
    print("\nExperiment completed successfully.")


if __name__ == "__main__":
    main()
