
"""Verify integrated optimized pipelines on the development set."""

import argparse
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
from src.pipeline import run, load_config


EXP = Path("experiments")


def main():
    """Verify optimized Pipelines A, B, and C against saved dev reference metrics."""

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--root",
        default="data/raw"
    )

    parser.add_argument(
        "--author",
        required=True
    )

    args = parser.parse_args()

    pairs = discover_pairs(args.root)

    if len(pairs) != 665:
        raise ValueError(
            f"Expected 665 pairs, found {len(pairs)}"
        )

    dev, _ = split_dev_test(pairs)

    if len(dev) != 463:
        raise ValueError("Invalid development size")

    # Verify historical development membership

    with open(
        EXP / "baselines_dev.csv",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        expected = {
            (r["organ"], r["image"])
            for r in csv.DictReader(file)
        }

    actual = {
        (r["organ"], r["image"].name)
        for r in dev
    }

    if actual != expected:
        raise ValueError(
            "Development membership mismatch"
        )

    print("Development images:", len(dev))
    print("Development split verified.")
    print("Test set will not be processed.")

    # Load previous optimization results

    with open(
        EXP / "optimized_pipelines_summary.csv",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        references = {
            row["pipeline"]: row
            for row in csv.DictReader(file)
        }

    summary = []

    for name in "ABC":

        config = load_config(name)

        reference = references[name]

        if config != json.loads(reference["parameters"]):
            raise ValueError(
                f"Pipeline {name} configuration mismatch"
            )

        run_id = uuid4().hex[:12]

        rows = []

        print("\n" + "=" * 60)
        print("VERIFYING PIPELINE", name)
        print("=" * 60)

        wall_start = time.perf_counter()

        for index, record in enumerate(dev, start=1):

            gray = load_image(
                record["image"],
                "gray"
            )

            gt = load_mask(record["mask"])

            start = time.perf_counter()

            stages, measurements = run(
                gray,
                name,
                config
            )

            elapsed = time.perf_counter() - start

            mask = stages["mask"]

            rows.append([

                record["organ"],
                record["image"].name,
                float(iou(mask, gt)),
                float(dice(mask, gt)),
                elapsed

            ])

            if index % 100 == 0:
                print(f"Processed {index}/{len(dev)}")

        wall_sec = time.perf_counter() - wall_start

        mean_iou = float(
            np.mean([r[2] for r in rows])
        )

        std_iou = float(
            np.std([r[2] for r in rows])
        )

        mean_dice = float(
            np.mean([r[3] for r in rows])
        )

        total_sec = sum(r[4] for r in rows)

        expected_iou = float(
            reference["optimized_iou"]
        )

        expected_dice = float(
            reference["mean_dice"]
        )

        iou_difference = abs(
            mean_iou - expected_iou
        )

        dice_difference = abs(
            mean_dice - expected_dice
        )

        verified = (
            iou_difference < 1e-6
            and dice_difference < 1e-6
        )

        status = "PASS" if verified else "FAIL"

        # Save per-image results

        with open(
            EXP / f"{run_id}_dev.csv",
            "w",
            newline="",
            encoding="utf-8"
        ) as file:

            writer = csv.writer(file)

            writer.writerow([
                "organ",
                "image",
                "iou",
                "dice",
                "sec"
            ])

            writer.writerows(rows)

        # Append master experiment log

        with open(
            EXP / "experiment_log.csv",
            "a",
            newline="",
            encoding="utf-8"
        ) as file:

            csv.writer(file).writerow([

                run_id,
                date.today().isoformat(),
                args.author,
                name,
                "full",
                "optimized_verification",
                json.dumps(config, sort_keys=True),
                42,
                total_sec,
                mean_iou

            ])

        summary.append([

            name,
            run_id,
            len(rows),
            expected_iou,
            mean_iou,
            std_iou,
            expected_dice,
            mean_dice,
            iou_difference,
            dice_difference,
            total_sec,
            wall_sec,
            status

        ])

        print("Expected IoU:", expected_iou)
        print("Actual IoU:", mean_iou)

        print("Expected Dice:", expected_dice)
        print("Actual Dice:", mean_dice)

        print("IoU difference:", iou_difference)
        print("Dice difference:", dice_difference)

        print(f"Processing time: {total_sec:.2f}s")
        print(f"Evaluation wall time: {wall_sec:.2f}s")

        print("Verification:", status)

    # Save final verification summary

    output = EXP / "final_development_verification.csv"

    with open(
        output,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.writer(file)

        writer.writerow([

            "pipeline",
            "run_id",
            "images",
            "expected_iou",
            "actual_iou",
            "std_iou",
            "expected_dice",
            "actual_dice",
            "iou_difference",
            "dice_difference",
            "total_processing_sec",
            "evaluation_wall_sec",
            "status"

        ])

        writer.writerows(summary)

    print("\n" + "=" * 60)
    print("FINAL DEVELOPMENT VERIFICATION")
    print("=" * 60)

    for row in summary:

        print(
            f"Pipeline {row[0]} | "
            f"IoU={row[4]:.6f} | "
            f"Dice={row[7]:.6f} | "
            f"Time={row[10]:.2f}s | "
            f"{row[-1]}"
        )

    print("\nSaved:", output)

    if all(row[-1] == "PASS" for row in summary):

        print("ALL PIPELINES VERIFIED SUCCESSFULLY")

    else:

        raise RuntimeError(
            "Pipeline verification failed. Check summary."
        )


if __name__ == "__main__":
    main()
