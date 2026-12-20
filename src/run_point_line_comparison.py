"""Compare isolated point and directional line detectors on the dev split."""

import csv
import json
import time

from pathlib import Path
from datetime import date
from uuid import uuid4

import cv2
import numpy as np

from src.data import (
    discover_pairs,
    split_dev_test,
    load_image,
    load_mask
)

from src.metrics import iou, dice

from src.segmentation import (
    point_response,
    line_response
)

from src.run_stage_comparisons import log_transform
from src.run_frequency_comparison import frequency_filter

from src.run_edge_comparison import (
    ground_truth_boundary,
    boundary_metrics,
    edges_to_mask
)


EXP = Path("experiments")
AUTHOR = "Donia"
SEED = 42

DIRECTIONS = [
    "horizontal",
    "vertical",
    "diagonal_45",
    "diagonal_135"
]


def detect(image, method):
    """Detect binary point or line features via reflect-101 response and Otsu.

    Computes ``point_response``, single-direction ``line_response``, or the
    pixel-wise maximum across all four directions (``'combined_lines'``),
    min-max normalizes to uint8 ``[0, 255]``, and thresholds with Otsu.
    Returns an all-False boolean mask if the response is constant.

    Args:
        image: 2D grayscale image array.
        method: ``'point'``, ``'combined_lines'``, or a direction in
            ``DIRECTIONS``.

    Returns:
        2D boolean feature map with the same shape as ``image``.
    """

    if method == "point":

        response = point_response(image)

    elif method == "combined_lines":

        response = np.maximum.reduce([
            line_response(image, direction)
            for direction in DIRECTIONS
        ])

    else:

        response = line_response(image, method)

    lo = response.min()
    hi = response.max()

    if hi == lo:
        return np.zeros(image.shape, dtype=bool)

    normalized = np.rint(
        (response - lo) * 255 / (hi - lo)
    ).astype(np.uint8)

    _, binary = cv2.threshold(
        normalized,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    return binary > 0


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


def main():
    """Benchmark point, directional line, and combined line detectors on dev."""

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

    methods = [
        "point",
        *DIRECTIONS,
        "combined_lines"
    ]

    summary = []

    for method in methods:

        print(f"\nEvaluating: {method}")

        rows = []

        run_id = (
            f"point_line_{method}_{uuid4().hex[:8]}"
        )

        for index, record in enumerate(dev, start=1):

            gray = load_image(record["image"], "gray")
            gt = load_mask(record["mask"])

            gt_boundary = ground_truth_boundary(gt)

            start = time.perf_counter()

            enhanced = log_transform(gray)

            filtered = frequency_filter(
                enhanced,
                "ideal",
                60,
                "lowpass"
            )

            edges = detect(filtered, method)

            mask = edges_to_mask(edges)

            elapsed = time.perf_counter() - start

            precision, recall, f1 = boundary_metrics(
                edges,
                gt_boundary,
                tolerance=2
            )

            rows.append({
                "organ": record["organ"],
                "image": record["image"].name,
                "boundary_precision": precision,
                "boundary_recall": recall,
                "boundary_f1": f1,
                "iou": iou(mask, gt),
                "dice": dice(mask, gt),
                "sec": elapsed
            })

            if index % 100 == 0:
                print(f"Processed {index}/{len(dev)}")

        save_csv(
            EXP / f"{run_id}_dev.csv",
            rows
        )

        result = {
            "method": method,
            "run_id": run_id,
            "images": len(rows),
            "mean_boundary_precision": np.mean([
                r["boundary_precision"] for r in rows
            ]),
            "mean_boundary_recall": np.mean([
                r["boundary_recall"] for r in rows
            ]),
            "mean_boundary_f1": np.mean([
                r["boundary_f1"] for r in rows
            ]),
            "mean_iou": np.mean([
                r["iou"] for r in rows
            ]),
            "mean_dice": np.mean([
                r["dice"] for r in rows
            ]),
            "total_processing_sec": sum(
                r["sec"] for r in rows
            )
        }

        summary.append(result)

        params = {
            "enhancement": "log",
            "frequency_filter": "ideal_lowpass",
            "cutoff": 60,
            "detector": method,
            "padding": "reflect101",
            "response_threshold": "otsu",
            "boundary_tolerance": 2,
            "edge_to_mask": "existing_edge_study_method"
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
                "point_line_study",
                "point_line_detection",
                method,
                json.dumps(params),
                SEED,
                result["total_processing_sec"],
                result["mean_iou"]
            ])

        print(
            f"Boundary F1: "
            f"{result['mean_boundary_f1']:.4f}"
        )

        print(f"IoU: {result['mean_iou']:.4f}")
        print(f"Dice: {result['mean_dice']:.4f}")

    summary.sort(
        key=lambda r: r["mean_boundary_f1"],
        reverse=True
    )

    save_csv(
        EXP / "point_line_comparison.csv",
        summary
    )

    print("\nBest method by Boundary F1:")
    print(summary[0])

    print("\nPoint and line comparison completed.")
    print("Test set was not evaluated.")


if __name__ == "__main__":
    main()