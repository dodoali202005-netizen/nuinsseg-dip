"""Evaluate nuclei counting accuracy for Pipelines A, B, and C on the dev set."""

import csv
import time
from pathlib import Path

import numpy as np

from src.data import (
    discover_pairs,
    split_dev_test,
    load_image,
    load_mask,
    load_instance_mask
)

from src.metrics import (
    instance_count,
    count_error,
    iou,
    dice
)

from src.pipeline import run


EXP = Path("experiments")
EXP.mkdir(exist_ok=True)


def main():
    """Validate instance masks and compute count error metrics on 463 dev images."""

    pairs = discover_pairs("data/raw")
    dev, _ = split_dev_test(pairs)

    assert len(pairs) == 665
    assert len(dev) == 463

    # Verify the original development split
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

    assert actual == expected, "Development split mismatch"

    print("Development images:", len(dev))

    # Validate annotation coverage
    records = []

    for record in dev:

        label_path = (
            record["image"].parent.parent
            / "label masks modify"
            / (record["image"].stem + ".tif")
        )

        if not label_path.is_file():
            raise FileNotFoundError(label_path)

        labels = load_instance_mask(label_path)
        gt = load_mask(record["mask"])

        if labels.shape != gt.shape:
            raise ValueError(
                f"Annotation shape mismatch: {label_path}"
            )

        records.append((
            record,
            instance_count(labels)
        ))

    print("Modified label masks verified:", len(records))

    summary = []

    for pipeline in ["A", "B", "C"]:

        print(f"\nEvaluating Pipeline {pipeline}")

        rows = []
        start = time.perf_counter()

        for index, (record, true_count) in enumerate(
            records, start=1
        ):

            gray = load_image(record["image"], "gray")
            gt = load_mask(record["mask"])

            stages, measurements = run(gray, pipeline)

            pred = stages["mask"]
            pred_count = int(measurements["count"])

            error = count_error(
                pred_count,
                true_count
            )

            rows.append({
                "organ": record["organ"],
                "image": record["image"].name,
                "true_count": true_count,
                "predicted_count": pred_count,
                "absolute_count_error": error,
                "signed_count_error": pred_count - true_count,
                "iou": iou(pred, gt),
                "dice": dice(pred, gt)
            })

            if index % 100 == 0:
                print(f"Processed {index}/{len(dev)}")

        elapsed = time.perf_counter() - start

        output = EXP / f"count_evaluation_{pipeline}.csv"

        with open(
            output,
            "w",
            newline="",
            encoding="utf-8"
        ) as f:

            writer = csv.DictWriter(
                f,
                fieldnames=list(rows[0].keys())
            )

            writer.writeheader()
            writer.writerows(rows)

        errors = np.array([
            r["absolute_count_error"] for r in rows
        ])

        signed_errors = np.array([
            r["signed_count_error"] for r in rows
        ])

        result = {
            "pipeline": pipeline,
            "images": len(rows),
            "mean_true_count": np.mean([
                r["true_count"] for r in rows
            ]),
            "mean_predicted_count": np.mean([
                r["predicted_count"] for r in rows
            ]),
            "count_mae": np.mean(errors),
            "count_rmse": np.sqrt(
                np.mean(errors.astype(float) ** 2)
            ),
            "median_count_error": np.median(errors),
            "count_bias": np.mean(signed_errors),
            "mean_iou": np.mean([
                r["iou"] for r in rows
            ]),
            "mean_dice": np.mean([
                r["dice"] for r in rows
            ]),
            "evaluation_sec": elapsed
        }

        summary.append(result)

        print(f"Count MAE: {result['count_mae']:.4f}")
        print(f"Count RMSE: {result['count_rmse']:.4f}")
        print(f"Count Bias: {result['count_bias']:.4f}")
        print(f"Mean IoU: {result['mean_iou']:.4f}")
        print(f"Mean Dice: {result['mean_dice']:.4f}")
        print(f"Evaluation time: {elapsed:.2f} sec")

    with open(
        EXP / "count_evaluation_summary.csv",
        "w",
        newline="",
        encoding="utf-8"
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(summary[0].keys())
        )

        writer.writeheader()
        writer.writerows(summary)

    best = min(summary, key=lambda r: r["count_mae"])

    print("\nBest pipeline by Count MAE:")
    print(best)

    print("\nCount evaluation completed.")
    print("Test set was not evaluated.")


if __name__ == "__main__":
    main()