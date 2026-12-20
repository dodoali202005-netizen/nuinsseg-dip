"""Benchmark per-stage and total runtime of optimized Pipelines A, B, and C."""

import csv
import json
import time
import platform

from pathlib import Path
from datetime import date
from uuid import uuid4

import cv2
import numpy as np

from src.data import load_image, load_mask
from src.metrics import iou, dice
from src.pipeline import run, load_config
from src.optimize_pipelines import get_development


EXP = Path("experiments")

AUTHOR = "Donia"
SEED = 42


STAGES = [
    "configuration",
    "enhancement",
    "filtering",
    "sharpening",
    "thresholding",
    "morphology",
    "hole_filling",
    "small_object_removal",
    "measurements",
    "overhead",
    "total"
]


EXPECTED = {
    "A": (
        0.3952836516847467,
        0.5205158306469235
    ),
    "B": (
        0.4056290576961774,
        0.5567537844931673
    ),
    "C": (
        0.41869618532020403,
        0.5697953299405544
    )
}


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


def summarize_stage(pipeline, stage, rows):
    """Compute timing distribution statistics (ms, s, share %) for one stage.

    Args:
        pipeline: Pipeline identifier (``'A'``, ``'B'``, or ``'C'``).
        stage: Stage name key matching ``<stage>_sec`` columns in ``rows``.
        rows: Per-image timing dicts containing ``total_sec`` and stage timings.

    Returns:
        Summary dict for the stage, or ``None`` if no non-null timings exist.
    """

    values = np.array([
        r[f"{stage}_sec"]
        for r in rows
        if r[f"{stage}_sec"] is not None
    ], dtype=float)

    if len(values) == 0:
        return None

    total_pipeline = sum(
        r["total_sec"] for r in rows
    )

    return {
        "pipeline": pipeline,
        "stage": stage,
        "images": len(values),
        "mean_ms": float(np.mean(values) * 1000),
        "median_ms": float(np.median(values) * 1000),
        "std_ms": float(np.std(values) * 1000),
        "min_ms": float(np.min(values) * 1000),
        "max_ms": float(np.max(values) * 1000),
        "p95_ms": float(np.percentile(values, 95) * 1000),
        "total_sec": float(np.sum(values)),
        "runtime_share_percent": float(
            np.sum(values) / total_pipeline * 100
        )
    }


def main():
    """Run warm-up and timed evaluations for Pipelines A, B, and C on dev."""

    dev = get_development()

    print("Development images:", len(dev))
    print("Test set will not be evaluated.")

    environment = {
        "platform": platform.platform(),
        "processor": platform.processor(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "opencv": cv2.__version__,
        "opencv_threads": cv2.getNumThreads(),
        "timing_unit": "seconds",
        "warmup_runs_per_pipeline": 3,
        "measured_images_per_pipeline": len(dev)
    }

    (EXP / "runtime_environment.json").write_text(
        json.dumps(environment, indent=4),
        encoding="utf-8"
    )

    stage_summary = []
    pipeline_summary = []
    log_rows = []

    for pipeline in ["A", "B", "C"]:

        print("\n" + "=" * 60)
        print("PIPELINE", pipeline)
        print("=" * 60)

        config = load_config(pipeline)

        run_id = (
            f"runtime_{pipeline}_"
            f"{uuid4().hex[:8]}"
        )

        # Warm-up runs are not included in results.

        warmup_image = load_image(
            dev[0]["image"], "gray"
        )

        for _ in range(3):

            run(
                warmup_image,
                pipeline,
                config,
                timings={}
            )

        rows = []

        wall_start = time.perf_counter()

        for index, record in enumerate(
            dev, start=1
        ):

            load_start = time.perf_counter()

            gray = load_image(
                record["image"], "gray"
            )

            gt = load_mask(record["mask"])

            loading_sec = (
                time.perf_counter() - load_start
            )

            timings = {}

            stages, measurements = run(
                gray,
                pipeline,
                config,
                timings=timings
            )

            mask = stages["mask"]

            metric_start = time.perf_counter()

            image_iou = iou(mask, gt)
            image_dice = dice(mask, gt)

            metrics_sec = (
                time.perf_counter() - metric_start
            )

            row = {
                "organ": record["organ"],
                "image": record["image"].name,
                "iou": image_iou,
                "dice": image_dice,
                "predicted_count": measurements["count"],
                "loading_sec": loading_sec,
                "metrics_sec": metrics_sec,
                "sec": timings["total"]
            }

            for stage in STAGES:

                row[f"{stage}_sec"] = (
                    timings.get(stage)
                )

            rows.append(row)

            if index % 100 == 0:

                print(
                    f"Processed {index}/{len(dev)}"
                )

        wall_sec = (
            time.perf_counter() - wall_start
        )

        mean_iou = float(np.mean([
            r["iou"] for r in rows
        ]))

        mean_dice = float(np.mean([
            r["dice"] for r in rows
        ]))

        expected_iou, expected_dice = EXPECTED[pipeline]

        assert abs(
            mean_iou - expected_iou
        ) < 1e-6

        assert abs(
            mean_dice - expected_dice
        ) < 1e-6

        print("Accuracy regression: PASS")

        total_processing = sum(
            r["total_sec"] for r in rows
        )

        current_stages = []

        for stage in STAGES:

            result = summarize_stage(
                pipeline, stage, rows
            )

            if result is not None:

                stage_summary.append(result)
                current_stages.append(result)

        bottleneck = max(
            [
                r for r in current_stages
                if r["stage"] not in (
                    "total", "overhead"
                )
            ],
            key=lambda r: r["total_sec"]
        )

        result = {
            "pipeline": pipeline,
            "run_id": run_id,
            "images": len(rows),
            "mean_iou": mean_iou,
            "mean_dice": mean_dice,
            "mean_runtime_ms": (
                total_processing / len(rows) * 1000
            ),
            "median_runtime_ms": float(
                np.median([
                    r["total_sec"] for r in rows
                ]) * 1000
            ),
            "p95_runtime_ms": float(
                np.percentile([
                    r["total_sec"] for r in rows
                ], 95) * 1000
            ),
            "total_processing_sec": total_processing,
            "total_loading_sec": sum(
                r["loading_sec"] for r in rows
            ),
            "total_metrics_sec": sum(
                r["metrics_sec"] for r in rows
            ),
            "evaluation_wall_sec": wall_sec,
            "images_per_second": (
                len(rows) / total_processing
            ),
            "bottleneck": bottleneck["stage"],
            "bottleneck_share_percent": (
                bottleneck["runtime_share_percent"]
            ),
            "regression_status": "PASS"
        }

        pipeline_summary.append(result)

        save_csv(
            EXP / f"{run_id}_dev.csv",
            rows
        )

        params = {
            "pipeline_parameters": config,
            "timing_scope": "pipeline_only",
            "warmup_runs": 3,
            "environment": environment
        }

        log_rows.append([
            run_id,
            date.today().isoformat(),
            AUTHOR,
            pipeline,
            "runtime_analysis",
            "per_stage_timing",
            json.dumps(params),
            SEED,
            total_processing,
            mean_iou
        ])

        print(f"\nMean IoU: {mean_iou:.6f}")
        print(f"Mean Dice: {mean_dice:.6f}")

        print(
            f"Mean runtime: "
            f"{result['mean_runtime_ms']:.3f} ms"
        )

        print(
            f"Median runtime: "
            f"{result['median_runtime_ms']:.3f} ms"
        )

        print(
            f"P95 runtime: "
            f"{result['p95_runtime_ms']:.3f} ms"
        )

        print(
            f"Total processing: "
            f"{total_processing:.3f} sec"
        )

        print(
            f"Evaluation wall time: "
            f"{wall_sec:.3f} sec"
        )

        print(
            f"Bottleneck: "
            f"{bottleneck['stage']} "
            f"({bottleneck['runtime_share_percent']:.2f}%)"
        )

        print("\nPer-stage results:")

        for stage in current_stages:

            print(
                f"{stage['stage']:25s} "
                f"{stage['mean_ms']:9.3f} ms | "
                f"{stage['runtime_share_percent']:6.2f}%"
            )

    save_csv(
        EXP / "runtime_stage_summary.csv",
        stage_summary
    )

    save_csv(
        EXP / "runtime_pipeline_summary.csv",
        pipeline_summary
    )

    with open(
        EXP / "experiment_log.csv",
        "a",
        newline="",
        encoding="utf-8"
    ) as f:

        csv.writer(f).writerows(log_rows)

    print("\nRuntime analysis completed.")

    print(
        "Total evaluation wall time:",
        round(sum(
            r["evaluation_wall_sec"]
            for r in pipeline_summary
        ), 3),
        "seconds"
    )

    print("All accuracy regression checks: PASS")
    print("Test set was not evaluated.")


if __name__ == "__main__":
    main()