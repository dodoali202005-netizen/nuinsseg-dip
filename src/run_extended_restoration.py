
"""Extended restoration experiments on the development set."""

import csv
import json
import time
import numpy as np

from datetime import date
from pathlib import Path
from uuid import uuid4

from src.data import (
    discover_pairs,
    split_dev_test,
    load_image,
    load_mask
)

from src.metrics import iou, dice
from src.restoration import order_filter

from src.data import add_noise
from src.metrics import mse as calculate_mse, psnr_from_mse as calculate_psnr

from src.run_stage_comparisons import (
    log_transform,
    segment
)

from src.run_sharpening_comparison import sharpen


SEED = 42
AUTHOR = "Donia"
EXP = Path("experiments")


def restore(image, method, size=3):
    """Apply an order-statistic restoration filter with replicate border padding.

    Pads ``image`` with ``mode='edge'`` (replicate) by ``size // 2`` before
    delegating to ``src.restoration.order_filter``, then crops back to the
    original shape so the effective border rule is replicate rather than
    reflect-101.

    Args:
        image: 2D uint8 grayscale image with values in ``[0, 255]``.
        method: Order-statistic method (``'median'``, ``'min'``, ``'max'``,
            ``'midpoint'``, or ``'alpha_trimmed'``).
        size: Positive odd window side length (``>= 3`` for ``'alpha_trimmed'``).

    Returns:
        2D uint8 restored grayscale image of the same shape in ``[0, 255]``.
    """

    # Match replicate padding used in previous experiments.

    pad = size // 2

    padded = np.pad(
        image,
        pad,
        mode="edge"
    )

    restored = order_filter(
        padded,
        k=size,
        method=method
    )

    return restored[pad:-pad, pad:-pad]


def main():
    """Evaluate min, max, midpoint, and alpha-trimmed filters and combine CSVs."""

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

        "min",
        "max",
        "midpoint",
        "alpha_trimmed"

    ]

    # Preserve previous experiment results.

    with open(
        EXP / "restoration_comparison.csv",
        newline="",
        encoding="utf-8-sig"
    ) as f:

        reader = csv.DictReader(f)

        fieldnames = reader.fieldnames

        previous_results = list(reader)

    if len(previous_results) != 24:
        raise ValueError(
            "Expected 24 previous restoration results"
        )

    results = []

    total = len(noise_configs) * len(methods)

    counter = 0

    print("Development images:", len(dev))
    print("New configurations:", total)
    print("Test set will not be processed.")

    for noise_index, (noise_type, level) in enumerate(
        noise_configs
    ):

        for method in methods:

            counter += 1

            run_id = uuid4().hex[:12]

            details = []

            elapsed = 0.0

            for image_index, pair in enumerate(dev):

                gray = load_image(
                    pair["image"],
                    "gray"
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

                restored = restore(
                    noisy,
                    method,
                    size=3
                )

                enhanced = log_transform(restored)

                sharpened = sharpen(
                    enhanced,
                    "sobel",
                    1.0
                )

                pred = segment(
                    sharpened,
                    "log"
                )

                duration = (
                    time.perf_counter() - start
                )

                elapsed += duration

                mse_value = calculate_mse(
                    gray,
                    restored
                )

                psnr_value = calculate_psnr(
                    mse_value
                )

                details.append([

                    pair["organ"],
                    pair["image"].name,
                    mse_value,
                    psnr_value,
                    float(iou(pred, gt)),
                    float(dice(pred, gt)),
                    duration

                ])

            mean_mse = float(
                np.mean([r[2] for r in details])
            )

            mean_psnr = float(
                np.mean([r[3] for r in details])
            )

            mean_iou = float(
                np.mean([r[4] for r in details])
            )

            std_iou = float(
                np.std([r[4] for r in details])
            )

            mean_dice = float(
                np.mean([r[5] for r in details])
            )

            result = {

                "run_id": run_id,
                "noise_type": noise_type,
                "noise_level": level,
                "method": method,
                "kernel_size": 3,
                "mean_mse": mean_mse,
                "mean_psnr": mean_psnr,
                "mean_iou": mean_iou,
                "std_iou": std_iou,
                "mean_dice": mean_dice,
                "mean_time_sec": elapsed / len(dev),
                "n_images": len(dev)

            }

            results.append(result)

            # Save per-image results.

            with open(
                EXP / f"{run_id}_dev.csv",
                "w",
                newline="",
                encoding="utf-8"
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
                "kernel_size": 3,
                "border": "replicate",
                "implementation": "numpy",
                "enhancement": "log",
                "sharpening": "sobel",
                "strength": 1.0,
                "threshold": "otsu",
                "opening": 3,
                "mean_mse": mean_mse,
                "mean_psnr": mean_psnr

            }

            if method == "alpha_trimmed":

                params["trim_low"] = 1
                params["trim_high"] = 1

            # Append experiment log.

            with open(
                EXP / "experiment_log.csv",
                "a",
                newline="",
                encoding="utf-8"
            ) as f:

                csv.writer(f).writerow([

                    run_id,
                    date.today().isoformat(),
                    AUTHOR,
                    "restoration_study",
                    "restoration",
                    method,
                    json.dumps(params),
                    SEED,
                    elapsed,
                    mean_iou

                ])

            print(

                f"[{counter}/{total}] | "
                f"{noise_type:12s} | "
                f"Level={level} | "
                f"{method:14s} | "
                f"MSE={mean_mse:.2f} | "
                f"PSNR={mean_psnr:.2f} | "
                f"IoU={mean_iou:.4f} | "
                f"Dice={mean_dice:.4f} | "
                f"Time={elapsed:.2f}s",

                flush=True

            )

    # Save new results separately.

    extended_path = (
        EXP / "extended_restoration_comparison.csv"
    )

    with open(
        extended_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(results)

    # Combine previous and new results.

    combined = previous_results + results

    combined_path = (
        EXP / "combined_restoration_comparison.csv"
    )

    with open(
        combined_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(combined)

    print("\n" + "=" * 65)
    print("BEST RESTORATION FILTERS")
    print("=" * 65)

    for noise_type, level in noise_configs:

        group = [

            r for r in combined

            if r["noise_type"] == noise_type

            and float(r["noise_level"]) == float(level)

        ]

        best_psnr = max(
            group,
            key=lambda r: float(r["mean_psnr"])
        )

        best_iou = max(
            group,
            key=lambda r: float(r["mean_iou"])
        )

        best_dice = max(
            group,
            key=lambda r: float(r["mean_dice"])
        )

        print(
            f"\n{noise_type} | Level={level}"
        )

        print(
            f"Best PSNR: {best_psnr['method']} "
            f"({float(best_psnr['mean_psnr']):.4f} dB)"
        )

        print(
            f"Best IoU: {best_iou['method']} "
            f"({float(best_iou['mean_iou']):.4f})"
        )

        print(
            f"Best Dice: {best_dice['method']} "
            f"({float(best_dice['mean_dice']):.4f})"
        )

    print("\nPrevious configurations:", len(previous_results))
    print("New configurations:", len(results))
    print("Combined configurations:", len(combined))

    print("\nSaved:", extended_path)
    print("Saved:", combined_path)

    print("\nEXTENDED RESTORATION COMPLETED")


if __name__ == "__main__":
    main()
