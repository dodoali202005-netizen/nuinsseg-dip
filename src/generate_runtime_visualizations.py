import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


EXP = Path("experiments")
OUT = Path("results/extended_visualizations")

OUT.mkdir(parents=True, exist_ok=True)


def read_csv(filename):

    with open(
        EXP / filename,
        newline="",
        encoding="utf-8"
    ) as f:

        return list(csv.DictReader(f))


def save(fig, filename):

    fig.tight_layout()

    path = OUT / filename

    fig.savefig(
        path,
        dpi=180,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("Saved:", path)


def runtime_comparison(rows):

    names = [
        r["pipeline"] for r in rows
    ]

    x = np.arange(len(names))

    fig, ax = plt.subplots(
        figsize=(10, 6)
    )

    metrics = [
        ("mean_runtime_ms", "Mean"),
        ("median_runtime_ms", "Median"),
        ("p95_runtime_ms", "P95")
    ]

    for index, (key, label) in enumerate(metrics):

        ax.bar(
            x + (index - 1) * 0.25,
            [float(r[key]) for r in rows],
            width=0.25,
            label=label
        )

    ax.set_xticks(x, names)

    ax.set_xlabel("Pipeline")
    ax.set_ylabel("Runtime (ms)")
    ax.set_title("Pipeline Runtime Comparison")

    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    save(
        fig,
        "30_runtime_comparison.png"
    )


def stage_breakdown(rows):

    pipelines = ["A", "B", "C"]

    stages = [
        "configuration",
        "enhancement",
        "filtering",
        "sharpening",
        "thresholding",
        "morphology",
        "hole_filling",
        "small_object_removal",
        "measurements",
        "overhead"
    ]

    fig, ax = plt.subplots(
        figsize=(12, 7)
    )

    bottom = np.zeros(3)

    for stage in stages:

        values = []

        for pipeline in pipelines:

            matches = [
                r for r in rows
                if r["pipeline"] == pipeline
                and r["stage"] == stage
            ]

            values.append(
                float(matches[0]["mean_ms"])
                if matches else 0
            )

        ax.bar(
            pipelines,
            values,
            bottom=bottom,
            label=stage.replace("_", " ").title()
        )

        bottom += np.array(values)

    ax.set_ylabel("Mean Runtime (ms)")
    ax.set_xlabel("Pipeline")

    ax.set_title(
        "Per-Stage Runtime Breakdown"
    )

    ax.legend(
        bbox_to_anchor=(1.02, 1),
        loc="upper left"
    )

    save(
        fig,
        "31_runtime_stage_breakdown.png"
    )


def accuracy_runtime_tradeoff(rows):

    fig, ax = plt.subplots(
        figsize=(9, 6)
    )

    for row in rows:

        x = float(row["mean_runtime_ms"])
        y = float(row["mean_iou"])

        ax.scatter(
            x, y, s=120,
            label=f"Pipeline {row['pipeline']}"
        )

        ax.annotate(
            f"{row['pipeline']}: {y:.4f}",
            (x, y),
            xytext=(8, 8),
            textcoords="offset points"
        )

    ax.set_xlabel("Mean Runtime (ms)")
    ax.set_ylabel("Mean IoU")

    ax.set_xlim(0, 75)
    ax.set_ylim(0, 0.5)

    ax.set_title(
        "Segmentation Accuracy vs Runtime"
    )

    ax.grid(alpha=0.3)
    ax.legend()

    save(
        fig,
        "32_accuracy_runtime_tradeoff.png"
    )


def main():

    pipelines = read_csv(
        "runtime_pipeline_summary.csv"
    )

    stages = read_csv(
        "runtime_stage_summary.csv"
    )

    assert len(pipelines) == 3

    runtime_comparison(pipelines)

    stage_breakdown(stages)

    accuracy_runtime_tradeoff(pipelines)

    print("All runtime figures saved.")


if __name__ == "__main__":
    main()