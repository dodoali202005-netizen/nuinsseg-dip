"""Frozen held-out test-set evaluation and failure-case export for Pipeline C."""

import csv
import json
import time
import hashlib
from pathlib import Path
from collections import defaultdict

import numpy as np
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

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

from src.optimize_pipelines import run_candidate


ROOT = Path(__file__).resolve().parents[1]

EXP = ROOT / "experiments"
DATA = ROOT / "data" / "raw"
CONFIG = ROOT / "configs" / "pipeline_final.json"
MANIFEST = ROOT / "configs" / "split_manifest.csv"

RESULTS = ROOT / "results" / "final_test"
WORST = RESULTS / "worst_20"

EXP.mkdir(exist_ok=True)
RESULTS.mkdir(parents=True, exist_ok=True)
WORST.mkdir(parents=True, exist_ok=True)


def save_csv(path, rows):
    """Write a non-empty list of dictionaries to a UTF-8 CSV file.

    Args:
        path: Output CSV file path.
        rows: Non-empty sequence of dicts sharing the same keys as header columns.
    """

    with open(
        path, "w",
        newline="", encoding="utf-8"
    ) as f:

        writer = csv.DictWriter(
            f, fieldnames=list(rows[0].keys())
        )

        writer.writeheader()
        writer.writerows(rows)


def verify_split():
    """Verify the 665-image stratified 463/202 split against baselines and manifest.

    Confirms zero overlap between development and test sets, checks development
    membership against ``experiments/baselines_dev.csv``, and verifies both
    splits match ``configs/split_manifest.csv``.

    Returns:
        List of held-out test record dicts ``{organ, image, mask}``.
    """

    pairs = discover_pairs(DATA)

    dev, test = split_dev_test(
        pairs,
        test_fraction=0.30,
        seed=42
    )

    assert len(pairs) == 665
    assert len(dev) == 463
    assert len(test) == 202

    dev_ids = {
        (r["organ"], r["image"].name)
        for r in dev
    }

    test_ids = {
        (r["organ"], r["image"].name)
        for r in test
    }

    assert not dev_ids.intersection(test_ids)

    with open(
        EXP / "baselines_dev.csv",
        newline="", encoding="utf-8"
    ) as f:

        expected_dev = {
            (r["organ"], r["image"])
            for r in csv.DictReader(f)
        }

    assert dev_ids == expected_dev

    with open(
        MANIFEST,
        newline="", encoding="utf-8"
    ) as f:

        manifest_rows = list(csv.DictReader(f))

    def actual_members(records):
        """Return normalized ``(organ, image_rel, mask_rel)`` tuples for a split."""

        return {
            (
                r["organ"],
                r["image"].relative_to(DATA).as_posix(),
                r["mask"].relative_to(DATA).as_posix()
            )
            for r in records
        }

    def manifest_members(split):
        """Return normalized ``(organ, image_rel, mask_rel)`` tuples from the manifest."""

        return {
            (
                r["organ"],
                r["image"].replace("\\", "/"),
                r["mask"].replace("\\", "/")
            )
            for r in manifest_rows
            if r["split"] == split
        }

    assert len(manifest_rows) == 665

    assert actual_members(dev) == manifest_members("dev")
    assert actual_members(test) == manifest_members("test")

    print("Dataset images:", len(pairs))
    print("Development images:", len(dev))
    print("Held-out test images:", len(test))
    print("Development/Test overlap: 0")
    print("Split manifest verification: PASS")

    return test


def summarize(rows):
    """Aggregate segmentation, counting, and runtime metrics across evaluation rows.

    Args:
        rows: Sequence of per-image metric dicts containing ``iou``, ``dice``,
            ``true_count``, ``predicted_count``, ``absolute_count_error``,
            ``signed_count_error``, and ``runtime_ms``.

    Returns:
        Dict of summary statistics including mean/std/median/min/max IoU,
        mean/std Dice, count MAE/RMSE/median/bias, and runtime totals in ms/s.
    """

    ious = np.array([r["iou"] for r in rows])
    dices = np.array([r["dice"] for r in rows])

    errors = np.array([
        r["absolute_count_error"] for r in rows
    ], dtype=float)

    signed = np.array([
        r["signed_count_error"] for r in rows
    ])

    return {
        "images": len(rows),

        "mean_iou": float(np.mean(ious)),
        "std_iou": float(np.std(ious)),
        "median_iou": float(np.median(ious)),
        "best_iou": float(np.max(ious)),
        "worst_iou": float(np.min(ious)),

        "mean_dice": float(np.mean(dices)),
        "std_dice": float(np.std(dices)),

        "mean_true_count": float(np.mean([
            r["true_count"] for r in rows
        ])),

        "mean_predicted_count": float(np.mean([
            r["predicted_count"] for r in rows
        ])),

        "count_mae": float(np.mean(errors)),

        "count_rmse": float(
            np.sqrt(np.mean(errors ** 2))
        ),

        "median_count_error": float(
            np.median(errors)
        ),

        "count_bias": float(np.mean(signed)),

        "mean_runtime_ms": float(np.mean([
            r["runtime_ms"] for r in rows
        ])),

        "total_processing_sec": float(sum(
            r["runtime_ms"] / 1000
            for r in rows
        ))
    }


def make_overlay(rgb, pred, gt):
    """Blend TP/FP/FN error colors onto an RGB tissue image.

    Applies alpha=0.6 blending with green ``[0, 255, 0]`` for true positives,
    red ``[255, 0, 0]`` for false positives, and blue ``[0, 100, 255]`` for
    false negatives.

    Args:
        rgb: RGB uint8 image array of shape ``(H, W, 3)`` in ``[0, 255]``.
        pred: 2D predicted foreground mask (bool or binary).
        gt: 2D ground-truth foreground mask (bool or binary).

    Returns:
        RGB uint8 overlay image of shape ``(H, W, 3)`` clipped to ``[0, 255]``.
    """

    pred = pred.astype(bool)
    gt = gt.astype(bool)

    tp = pred & gt
    fp = pred & ~gt
    fn = ~pred & gt

    overlay = rgb.copy().astype(float)

    overlay[tp] = (
        0.4 * overlay[tp]
        + 0.6 * np.array([0, 255, 0])
    )

    overlay[fp] = (
        0.4 * overlay[fp]
        + 0.6 * np.array([255, 0, 0])
    )

    overlay[fn] = (
        0.4 * overlay[fn]
        + 0.6 * np.array([0, 100, 255])
    )

    return np.clip(
        overlay, 0, 255
    ).astype(np.uint8)


def save_failure(rank, row, record, stages):
    """Export per-stage images, error overlay, panel figure, and JSON for one failure case.

    Args:
        rank: 1-based failure rank ordered by ascending IoU.
        row: Per-image evaluation dict containing metrics and failure metadata.
        record: Dataset record dict with ``image`` and ``mask`` paths.
        stages: Dict of intermediate Pipeline C image arrays (uint8 or bool).
    """

    folder = WORST / (
        f"{rank:02d}_"
        f"{Path(row['image']).stem}"
    )

    folder.mkdir(parents=True, exist_ok=True)

    rgb = load_image(record["image"], "rgb")
    gt = load_mask(record["mask"])
    pred = stages["mask"].astype(bool)

    overlay = make_overlay(rgb, pred, gt)

    plt.imsave(folder / "original.png", rgb)

    plt.imsave(
        folder / "ground_truth.png",
        gt,
        cmap="gray",
        vmin=0,
        vmax=1
    )

    plt.imsave(
        folder / "prediction.png",
        pred,
        cmap="gray",
        vmin=0,
        vmax=1
    )

    plt.imsave(
        folder / "error_overlay.png",
        overlay
    )

    for name, image in stages.items():

        if not isinstance(image, np.ndarray):
            continue

        if image.ndim == 2:

            vmax = (
                1 if image.dtype == bool else 255
            )

            plt.imsave(
                folder / f"stage_{name}.png",
                image,
                cmap="gray",
                vmin=0,
                vmax=vmax
            )

        elif image.ndim == 3:

            plt.imsave(
                folder / f"stage_{name}.png",
                image
            )

    fig, axes = plt.subplots(
        2, 4, figsize=(16, 8)
    )

    panels = [
        ("Original", rgb),
        ("Enhanced", stages.get("enhanced")),
        ("Filtered", stages.get("filtered")),
        ("Sharpened", stages.get("sharpened")),
        ("Thresholded", stages.get("segmented")),
        ("Prediction", pred),
        ("Ground Truth", gt),
        ("Error Overlay", overlay)
    ]

    for ax, (title, image) in zip(
        axes.ravel(), panels
    ):

        if image is not None:

            if image.ndim == 2:
                ax.imshow(
                    image,
                    cmap="gray",
                    vmin=0,
                    vmax=(
                        1 if image.dtype == bool
                        else 255
                    )
                )
            else:
                ax.imshow(image)

        ax.set_title(title)
        ax.axis("off")

    fig.suptitle(
        f"Failure #{rank} | {row['organ']} | "
        f"IoU={row['iou']:.4f} | "
        f"Dice={row['dice']:.4f}"
    )

    fig.text(
        0.5, 0.02,
        "Green: True Positive | "
        "Red: False Positive | "
        "Blue: False Negative",
        ha="center"
    )

    fig.tight_layout(
        rect=[0, 0.05, 1, 0.95]
    )

    fig.savefig(
        folder / "failure_panel.png",
        dpi=130
    )

    plt.close(fig)

    (folder / "metrics.json").write_text(
        json.dumps(row, indent=4),
        encoding="utf-8"
    )


def main():
    """Run frozen Pipeline C evaluation on the 202 held-out test images.

    Verifies configuration SHA256 integrity, split membership, and instance
    annotation coverage, writes per-image/per-organ/summary/runtime CSVs, and
    exports visual artifacts for the 20 lowest-IoU test cases.
    """

    print("=" * 65)
    print("FINAL HELD-OUT TEST EVALUATION")
    print("=" * 65)

    config_bytes = CONFIG.read_bytes()

    config = json.loads(config_bytes)

    config_hash = hashlib.sha256(
        config_bytes
    ).hexdigest()

    print("Final configuration SHA256:")
    print(config_hash)

    test = verify_split()

    records = []

    # Verify annotation coverage before evaluation.

    for record in test:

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

    print("Instance annotation coverage: PASS")

    rows = []
    runtime_rows = []
    worst_cache = []

    evaluation_start = time.perf_counter()

    for index, (record, true_count) in enumerate(
        records, start=1
    ):

        gray = load_image(
            record["image"], "gray"
        )

        gt = load_mask(record["mask"])

        timings = {}

        start = time.perf_counter()

        stages, measurements = run_candidate(
            gray,
            "C",
            config,
            timings=timings
        )

        elapsed = time.perf_counter() - start

        pred = stages["mask"].astype(bool)

        pred_count = int(measurements["count"])

        tp = int(np.sum(pred & gt))
        fp = int(np.sum(pred & ~gt))
        fn = int(np.sum(~pred & gt))

        precision = (
            tp / (tp + fp)
            if tp + fp else 0.0
        )

        recall = (
            tp / (tp + fn)
            if tp + fn else 0.0
        )

        row = {
            "organ": record["organ"],
            "image": record["image"].name,

            "iou": float(iou(pred, gt)),
            "dice": float(dice(pred, gt)),

            "precision": precision,
            "recall": recall,

            "true_count": true_count,
            "predicted_count": pred_count,

            "absolute_count_error": count_error(
                pred_count, true_count
            ),

            "signed_count_error":
                pred_count - true_count,

            "true_positive_pixels": tp,
            "false_positive_pixels": fp,
            "false_negative_pixels": fn,

            "runtime_ms": elapsed * 1000
        }

        rows.append(row)

        for stage, seconds in timings.items():

            runtime_rows.append({
                "organ": record["organ"],
                "image": record["image"].name,
                "stage": stage,
                "runtime_ms": seconds * 1000
            })

        # Keep only the 20 lowest-IoU cases.

        worst_cache.append(
            (row, record, stages)
        )

        worst_cache.sort(
            key=lambda item: (
                item[0]["iou"],
                item[0]["organ"],
                item[0]["image"]
            )
        )

        if len(worst_cache) > 20:
            worst_cache.pop()

        if index % 25 == 0 or index == len(records):

            print(
                f"Processed {index}/{len(records)}"
            )

    evaluation_sec = (
        time.perf_counter() - evaluation_start
    )

    assert len(rows) == 202

    summary = summarize(rows)

    summary["pipeline"] = "C"
    summary["split"] = "test"
    summary["split_seed"] = 42
    summary["config_sha256"] = config_hash
    summary["evaluation_wall_sec"] = evaluation_sec

    save_csv(
        EXP / "final_test_summary.csv",
        [summary]
    )

    save_csv(
        EXP / "final_test_per_image.csv",
        rows
    )

    save_csv(
        EXP / "final_test_runtime.csv",
        runtime_rows
    )

    # Performance per organ.

    groups = defaultdict(list)

    for row in rows:
        groups[row["organ"]].append(row)

    organ_rows = []

    for organ, group in sorted(groups.items()):

        organ_rows.append({
            "organ": organ,
            **summarize(group)
        })

    save_csv(
        EXP / "final_test_per_organ.csv",
        organ_rows
    )

    # Mean runtime per stage.

    stage_groups = defaultdict(list)

    for row in runtime_rows:

        stage_groups[row["stage"]].append(
            row["runtime_ms"]
        )

    stage_summary = []

    for stage, values in sorted(
        stage_groups.items()
    ):

        stage_summary.append({
            "stage": stage,
            "images": len(values),
            "mean_runtime_ms": float(
                np.mean(values)
            ),
            "std_runtime_ms": float(
                np.std(values)
            ),
            "total_runtime_sec": float(
                np.sum(values) / 1000
            )
        })

    save_csv(
        EXP / "final_test_stage_runtime_summary.csv",
        stage_summary
    )

    # Export worst 20 cases for visual inspection.

    print("\nExporting worst 20 cases...")

    worst_rows = []

    for rank, (row, record, stages) in enumerate(
        worst_cache, start=1
    ):

        fp = row["false_positive_pixels"]
        fn = row["false_negative_pixels"]

        if fp > 1.5 * fn:

            error_pattern = "over_segmentation"

        elif fn > 1.5 * fp:

            error_pattern = "under_segmentation"

        else:

            error_pattern = "mixed_errors"

        failure_row = {
            "rank": rank,
            **row,
            "automatic_error_pattern": error_pattern,
            "manual_failure_category": "",
            "visual_observation": "",
            "proposed_improvement": ""
        }

        worst_rows.append(failure_row)

        save_failure(
            rank,
            failure_row,
            record,
            stages
        )

        print(
            f"Failure {rank:02d}/20 saved"
        )

    save_csv(
        EXP / "worst_20_test_images.csv",
        worst_rows
    )

    # Verify frozen configuration was not modified.

    assert hashlib.sha256(
        CONFIG.read_bytes()
    ).hexdigest() == config_hash

    print("\n" + "=" * 65)
    print("FINAL TEST EVALUATION COMPLETED")
    print("=" * 65)

    for key, value in summary.items():

        if isinstance(value, float):
            print(f"{key}: {value:.6f}")
        else:
            print(f"{key}: {value}")

    print("\nWorst 20 cases exported.")
    print("Frozen configuration unchanged: PASS")
    print("Manual failure inspection remains required.")
    print("Results saved to:", EXP)
    print("Failure images saved to:", WORST)


if __name__ == "__main__":
    main()
