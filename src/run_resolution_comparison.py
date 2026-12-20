"""Evaluate Pipelines A, B, and C under spatial and gray-level degradation."""

import csv
import json
import time

from pathlib import Path
from datetime import date
from uuid import uuid4

import numpy as np

from src.data import (
    discover_pairs,
    split_dev_test,
    load_image,
    load_mask,
    reduce_spatial_resolution,
    reduce_gray_levels
)

from src.metrics import iou, dice, mse, psnr
from src.pipeline import run, load_config


EXP = Path("experiments")
AUTHOR = "Donia"
SEED = 42


def save_csv(path, rows):
    """Write a non-empty sequence of dicts to a UTF-8 CSV file.

    Args:
        path: Output CSV file path.
        rows: Non-empty sequence of dicts sharing header column names.
    """

    with open(
        path, "w", newline="", encoding="utf-8"
    ) as f:

        writer = csv.DictWriter(
            f, fieldnames=list(rows[0].keys())
        )

        writer.writeheader()
        writer.writerows(rows)


def degrade_image(gray, method, level):
    """Apply no degradation, spatial down/upsampling, or gray-level quantization.

    Args:
        gray: 2D uint8 grayscale image with intensities in ``[0, 255]``.
        method: ``'original'``, ``'spatial'``, or ``'gray_levels'``.
        level: Target square side length (for ``'spatial'``) or quantization
            level count in ``[2, 256]`` (for ``'gray_levels'``).

    Returns:
        2D uint8 grayscale image of the same shape as ``gray``.

    Raises:
        ValueError: If ``method`` is not recognized.
    """

    if method == "original":
        return gray.copy()

    if method == "spatial":
        return reduce_spatial_resolution(
            gray, level
        )

    if method == "gray_levels":
        return reduce_gray_levels(
            gray, level
        )

    raise ValueError(method)


def main():
    """Run resolution and quantization experiments for Pipelines A, B, and C on dev."""

    pairs = discover_pairs("data/raw")
    dev, _ = split_dev_test(pairs)

    assert len(pairs) == 665
    assert len(dev) == 463

    with open(
        EXP / "baselines_dev.csv",
        newline="",
        encoding="utf-8"
    ) as f:

        expected = {
            (r["organ"], r["image"])
            for r in csv.DictReader(f)
        }

    actual = {
        (r["organ"], r["image"].name)
        for r in dev
    }

    assert actual == expected

    print("Development images:", len(dev))

    configurations = [
        ("original", 512),
        ("spatial", 256),
        ("spatial", 128),
        ("spatial", 64),
        ("gray_levels", 64),
        ("gray_levels", 16),
        ("gray_levels", 4),
        ("gray_levels", 2)
    ]

    summary = []

    for pipeline in ["A", "B", "C"]:

        config = load_config(pipeline)

        for method, level in configurations:

            print(
                f"\nPipeline {pipeline} | "
                f"{method} | {level}"
            )

            run_id = (
                f"resolution_{pipeline}_{method}_"
                f"{level}_{uuid4().hex[:8]}"
            )

            rows = []

            for index, record in enumerate(
                dev, start=1
            ):

                gray = load_image(
                    record["image"], "gray"
                )

                gt = load_mask(record["mask"])

                assert gray.shape == (512, 512)

                degraded = degrade_image(
                    gray, method, level
                )

                start = time.perf_counter()

                stages, measurements = run(
                    degraded,
                    pipeline,
                    config
                )

                elapsed = (
                    time.perf_counter() - start
                )

                mask = stages["mask"]

                rows.append({
                    "organ": record["organ"],
                    "image": record["image"].name,
                    "iou": iou(mask, gt),
                    "dice": dice(mask, gt),
                    "mse": mse(gray, degraded),
                    "psnr": psnr(gray, degraded),
                    "predicted_count": measurements["count"],
                    "sec": elapsed
                })

                if index % 100 == 0:

                    print(
                        f"Processed {index}/{len(dev)}"
                    )

            save_csv(
                EXP / f"{run_id}_dev.csv",
                rows
            )

            result = {
                "pipeline": pipeline,
                "method": method,
                "level": level,
                "run_id": run_id,
                "images": len(rows),
                "mean_iou": float(np.mean([
                    r["iou"] for r in rows
                ])),
                "std_iou": float(np.std([
                    r["iou"] for r in rows
                ])),
                "mean_dice": float(np.mean([
                    r["dice"] for r in rows
                ])),
                "mean_mse": float(np.mean([
                    r["mse"] for r in rows
                ])),
                "mean_psnr": float(np.mean([
                    r["psnr"] for r in rows
                ])),
                "mean_predicted_count": float(np.mean([
                    r["predicted_count"] for r in rows
                ])),
                "total_processing_sec": sum(
                    r["sec"] for r in rows
                )
            }

            summary.append(result)

            params = {
                "degradation": method,
                "level": level,
                "original_shape": [512, 512],
                "evaluation_shape": [512, 512],
                "downsampling": "INTER_AREA",
                "upsampling": "INTER_LINEAR",
                "quantization": "uniform",
                "pipeline_parameters": config,
                "timing_scope": "pipeline_only"
            }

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
                    pipeline,
                    "resolution_study",
                    method,
                    json.dumps(params),
                    SEED,
                    result["total_processing_sec"],
                    result["mean_iou"]
                ])

            print(
                f"IoU: {result['mean_iou']:.4f}"
            )

            print(
                f"Dice: {result['mean_dice']:.4f}"
            )

            print(
                f"MSE: {result['mean_mse']:.4f}"
            )

            print(
                f"PSNR: {result['mean_psnr']:.4f}"
            )

    save_csv(
        EXP / "resolution_comparison.csv",
        summary
    )

    expected_original = {
        "A": 0.3952836516847467,
        "B": 0.4056290576961774,
        "C": 0.41869618532020403
    }

    print("\nOriginal image regression check:")

    for pipeline in ["A", "B", "C"]:

        original = next(
            r for r in summary
            if r["pipeline"] == pipeline
            and r["method"] == "original"
        )

        difference = abs(
            original["mean_iou"]
            - expected_original[pipeline]
        )

        assert difference < 1e-6, (
            f"Pipeline {pipeline} regression detected"
        )

        print(f"Pipeline {pipeline}: PASS")

    print("\nResolution comparison completed.")
    print("Test set was not evaluated.")


if __name__ == "__main__":
    main()