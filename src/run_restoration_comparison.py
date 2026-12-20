"""Evaluate baseline mean, Gaussian, and median restoration filters on dev."""

import csv
import json
import time
import numpy as np

from datetime import date
from pathlib import Path
from uuid import uuid4

from src.data import discover_pairs, split_dev_test
from src.data import load_image, load_mask, add_noise
from src.metrics import iou, dice, mse as calculate_mse, psnr_from_mse as calculate_psnr

from src.run_stage_comparisons import log_transform, segment
from src.run_smoothing_comparison import smooth
from src.run_sharpening_comparison import sharpen


SEED = 42


def main():
    """Benchmark none, mean, Gaussian, and median 3x3 filters across noise levels."""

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

    noise_configs = [
        ("gaussian", 10),
        ("gaussian", 20),
        ("gaussian", 30),
        ("salt_pepper", 0.01),
        ("salt_pepper", 0.03),
        ("salt_pepper", 0.05)
    ]

    methods = [
        "none",
        "mean",
        "gaussian",
        "median"
    ]

    results = []

    Path("experiments").mkdir(exist_ok=True)

    print("Development images:", len(dev))
    print("Configurations:", 24)
    print("Starting restoration comparisons...\n")

    for noise_index, (noise_type, level) in enumerate(
        noise_configs
    ):

        for method in methods:

            run_id = uuid4().hex[:12]

            mse_scores = []
            psnr_scores = []
            iou_scores = []
            dice_scores = []

            elapsed = 0
            details = []

            for image_index, pair in enumerate(dev):

                gray = load_image(
                    pair["image"], "gray"
                )

                gt = load_mask(pair["mask"])

                image_seed = (
                    SEED
                    + noise_index * 100000
                    + image_index
                )

                noisy = add_noise(
                    gray,
                    noise_type,
                    level,
                    image_seed
                )

                start = time.perf_counter()

                restored = smooth(
                    noisy, method, 3
                )

                enhanced = log_transform(restored)

                sharpened = sharpen(
                    enhanced, "sobel", 1.0
                )

                pred = segment(sharpened, "log")

                duration = (
                    time.perf_counter() - start
                )

                elapsed += duration

                mse_value = calculate_mse(
                    gray, restored
                )

                psnr_value = calculate_psnr(
                    mse_value
                )

                iou_value = iou(pred, gt)
                dice_value = dice(pred, gt)

                mse_scores.append(mse_value)
                psnr_scores.append(psnr_value)
                iou_scores.append(iou_value)
                dice_scores.append(dice_value)

                details.append([
                    pair["organ"],
                    pair["image"].name,
                    mse_value,
                    psnr_value,
                    iou_value,
                    dice_value,
                    duration
                ])

            mean_mse = float(np.mean(mse_scores))
            mean_psnr = float(np.mean(psnr_scores))
            mean_iou = float(np.mean(iou_scores))
            mean_dice = float(np.mean(dice_scores))
            std_iou = float(np.std(iou_scores))

            results.append([
                run_id,
                noise_type,
                level,
                method,
                0 if method == "none" else 3,
                mean_mse,
                mean_psnr,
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
                    "mse",
                    "psnr",
                    "iou",
                    "dice",
                    "sec"
                ])

                writer.writerows(details)

            params = {
                "noise_type": noise_type,
                "noise_level": level,
                "restoration": method,
                "kernel_size": (
                    0 if method == "none" else 3
                ),
                "border": "replicate",
                "enhancement": "log",
                "sharpening": "sobel",
                "strength": 1.0,
                "threshold": "otsu",
                "opening": 3,
                "mean_mse": mean_mse,
                "mean_psnr": mean_psnr
            }

            with open(
                "experiments/experiment_log.csv",
                "a", newline=""
            ) as f:

                csv.writer(f).writerow([
                    run_id,
                    date.today(),
                    "Donia",
                    "restoration_study",
                    "restoration",
                    method,
                    json.dumps(params),
                    SEED,
                    elapsed,
                    mean_iou
                ])

            print(
                f"{noise_type:12s} | "
                f"Level: {level:5} | "
                f"{method:8s} | "
                f"MSE: {mean_mse:.2f} | "
                f"PSNR: {mean_psnr:.2f} | "
                f"IoU: {mean_iou:.4f} | "
                f"Dice: {mean_dice:.4f}",
                flush=True
            )

    with open(
        "experiments/restoration_comparison.csv",
        "w", newline=""
    ) as f:

        writer = csv.writer(f)

        writer.writerow([
            "run_id",
            "noise_type",
            "noise_level",
            "method",
            "kernel_size",
            "mean_mse",
            "mean_psnr",
            "mean_iou",
            "std_iou",
            "mean_dice",
            "mean_time_sec",
            "n_images"
        ])

        writer.writerows(results)

    print("\nBEST RESTORATION PER NOISE LEVEL:")

    for noise_type, level in noise_configs:

        group = [
            r for r in results
            if r[1] == noise_type and r[2] == level
        ]

        best_psnr = max(group, key=lambda r: r[6])
        best_iou = max(group, key=lambda r: r[7])

        print(
            f"{noise_type} | Level: {level} | "
            f"Best PSNR: {best_psnr[3]} "
            f"({best_psnr[6]:.2f} dB) | "
            f"Best IoU: {best_iou[3]} "
            f"({best_iou[7]:.4f})"
        )

    print("\nExperiment completed successfully.")


if __name__ == "__main__":
    main()
