"""Log paired spatial-vs-frequency equivalence results to the master experiment log."""

import csv
import json
from pathlib import Path
from datetime import date

import pandas as pd


EXP = Path("experiments")
LOG = EXP / "experiment_log.csv"

AUTHOR = "Donia"
SEED = 42


def main():
    """Append unlogged spatial/frequency equivalence runs to ``experiment_log.csv``.

    Reads the 6-row summary CSV and corresponding 463-image detail CSVs, writes
    standardized per-image ``*_dev.csv`` files, and appends missing log rows.
    """

    summary = pd.read_csv(
        EXP / "spatial_frequency_comparison.csv"
    )

    assert len(summary) == 6

    with LOG.open(
        newline="", encoding="utf-8"
    ) as f:

        reader = csv.DictReader(f)
        fields = reader.fieldnames
        existing = list(reader)

    existing_ids = {
        row["run_id"] for row in existing
    }

    new_rows = []

    for _, config in summary.iterrows():

        method = config["filter"]
        size = int(config["kernel_size"])

        source = pd.read_csv(
            EXP / f"spatial_frequency_{method}_{size}.csv"
        )

        assert len(source) == 463

        for domain in ["spatial", "frequency"]:

            run_id = f"equivalence_{method}_{size}_{domain}"

            if run_id in existing_ids:
                print("Already logged:", run_id)
                continue

            params = {
                "filter": method,
                "kernel_size": size,
                "domain": domain,
                "padding": "reflect101",
                "enhancement": "log",
                "sharpening": "sobel",
                "sharpen_strength": 1.0,
                "threshold": "otsu",
                "morphology": "erosion",
                "morph_size": 5,
                "morph_shape": "ellipse",
                "timing_scope": "filtering_only",
                "rounding_decimals": 9
            }

            per_image = source[
                [
                    "organ",
                    "image",
                    f"{domain}_iou",
                    f"{domain}_dice",
                    f"{domain}_sec"
                ]
            ].copy()

            per_image.columns = [
                "organ", "image", "iou", "dice", "sec"
            ]

            per_image.to_csv(
                EXP / f"{run_id}_dev.csv",
                index=False
            )

            new_rows.append({
                "run_id": run_id,
                "date": date.today().isoformat(),
                "author": AUTHOR,
                "pipeline": "spatial_frequency_study",
                "stage": "filter_equivalence",
                "method": f"{domain}_{method}",
                "parameters": json.dumps(params),
                "seed": SEED,
                "processing_time_sec": float(
                    per_image["sec"].sum()
                ),
                "dev_iou": float(
                    per_image["iou"].mean()
                )
            })

            existing_ids.add(run_id)

    with LOG.open(
        "a", newline="", encoding="utf-8"
    ) as f:

        writer = csv.DictWriter(
            f, fieldnames=fields
        )

        writer.writerows(new_rows)

    print("New experiments logged:", len(new_rows))
    print("Total logged experiments:",
          len(existing) + len(new_rows))

    print("PASS: Experiment log updated")


if __name__ == "__main__":
    main()