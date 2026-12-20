"""Run controlled single-stage ablation studies for Pipeline C on the dev split."""

import csv
import json
import time
from pathlib import Path
from datetime import date
from uuid import uuid4
from unittest.mock import patch

import numpy as np

from src.data import load_image, load_mask
from src.metrics import iou, dice
from src import optimize_pipelines as opt


AUTHOR = "Donia"
SEED = 42

EXP = Path("experiments")
CONFIG = Path("configs/pipeline_C_optimized.json")

EXP.mkdir(exist_ok=True)


def run_ablation(gray, config, experiment):
    """Execute Pipeline C with one designated stage disabled for ablation.

    Args:
        gray: 2D uint8 grayscale image with intensities in ``[0, 255]``.
        config: Base Pipeline C configuration dictionary.
        experiment: One of ``'full_pipeline'``, ``'no_enhancement'``,
            ``'no_filtering'``, ``'no_sharpening'``, ``'no_morphology'``,
            ``'no_hole_filling'``, or ``'no_small_object_removal'``.

    Returns:
        Tuple ``(stages, measurements)`` produced by
        ``optimize_pipelines.run_candidate``.
    """

    cfg = config.copy()

    if experiment == "no_enhancement":
        cfg["enhancement"] = "raw"

    elif experiment == "no_sharpening":
        cfg["sharpen_strength"] = 0.0

    elif experiment == "no_hole_filling":
        cfg["fill_holes"] = False

    if experiment == "no_filtering":

        with patch.object(
            opt,
            "denoise",
            side_effect=lambda image, method: image.copy()
        ):
            return opt.run_candidate(gray, "C", cfg)

    original_morphology = opt.apply_morphology

    def controlled_morphology(mask, method, *args, **kwargs):
        """Pass through or skip morphological steps according to the ablation name."""

        if (
            experiment == "no_morphology"
            and method == cfg["morphology"]
        ):
            return mask.copy()

        if (
            experiment == "no_small_object_removal"
            and method == "remove_small_objects"
        ):
            return mask.copy()

        return original_morphology(
            mask, method, *args, **kwargs
        )

    with patch.object(
        opt,
        "apply_morphology",
        side_effect=controlled_morphology
    ):
        return opt.run_candidate(gray, "C", cfg)


def main():
    """Run all seven Pipeline C ablation experiments (E0-E6) on 463 dev images."""

    config = json.loads(
        CONFIG.read_text(encoding="utf-8")
    )

    dev = opt.get_development()

    experiments = [
        ("E0", "full_pipeline"),
        ("E1", "no_enhancement"),
        ("E2", "no_filtering"),
        ("E3", "no_sharpening"),
        ("E4", "no_morphology"),
        ("E5", "no_hole_filling"),
        ("E6", "no_small_object_removal")
    ]

    summary = []
    all_rows = []
    log_rows = []

    reference_iou = None
    reference_dice = None

    print("=" * 65)
    print("CONTROLLED ABLATION STUDIES")
    print("Development images:", len(dev))
    print("Test set will NOT be processed.")
    print("=" * 65)

    for experiment_id, experiment in experiments:

        run_id = uuid4().hex[:12]

        scores_iou = []
        scores_dice = []
        runtimes = []

        print("\nRunning:", experiment_id, experiment)

        wall_start = time.perf_counter()

        for index, record in enumerate(dev, start=1):

            gray = load_image(
                record["image"], "gray"
            )

            gt = load_mask(record["mask"])

            start = time.perf_counter()

            stages, measurements = run_ablation(
                gray, config, experiment
            )

            elapsed = time.perf_counter() - start

            pred = stages["mask"]

            score_iou = iou(pred, gt)
            score_dice = dice(pred, gt)

            scores_iou.append(score_iou)
            scores_dice.append(score_dice)
            runtimes.append(elapsed)

            all_rows.append({
                "run_id": run_id,
                "experiment_id": experiment_id,
                "experiment": experiment,
                "organ": record["organ"],
                "image": Path(record["image"]).name,
                "iou": score_iou,
                "dice": score_dice,
                "runtime_ms": elapsed * 1000
            })

            if index % 100 == 0 or index == len(dev):
                print(f"  {index}/{len(dev)} images")

        mean_iou = float(np.mean(scores_iou))
        std_iou = float(np.std(scores_iou))

        mean_dice = float(np.mean(scores_dice))
        std_dice = float(np.std(scores_dice))

        total_sec = float(sum(runtimes))

        wall_sec = time.perf_counter() - wall_start

        if experiment == "full_pipeline":

            reference_iou = mean_iou
            reference_dice = mean_dice

            expected_iou = 0.41869618532020403
            expected_dice = 0.5697953299405544

            if not np.isclose(
                mean_iou,
                expected_iou,
                atol=1e-8,
                rtol=0
            ):
                raise RuntimeError(
                    "Full pipeline IoU regression detected"
                )

            if not np.isclose(
                mean_dice,
                expected_dice,
                atol=1e-8,
                rtol=0
            ):
                raise RuntimeError(
                    "Full pipeline Dice regression detected"
                )

            print("Reference regression check: PASS")

        delta_iou = mean_iou - reference_iou
        delta_dice = mean_dice - reference_dice

        summary.append({
            "run_id": run_id,
            "experiment_id": experiment_id,
            "experiment": experiment,
            "images": len(dev),
            "mean_iou": mean_iou,
            "std_iou": std_iou,
            "mean_dice": mean_dice,
            "std_dice": std_dice,
            "delta_iou": delta_iou,
            "delta_dice": delta_dice,
            "mean_runtime_ms": float(
                np.mean(runtimes) * 1000
            ),
            "total_processing_sec": total_sec,
            "wall_sec": wall_sec
        })

        log_rows.append([
            run_id,
            date.today().isoformat(),
            AUTHOR,
            "C",
            "full",
            "controlled_ablation",
            json.dumps({
                "base_config": config,
                "ablation": experiment
            }, sort_keys=True),
            SEED,
            total_sec,
            mean_iou
        ])

        print(f"Mean IoU:  {mean_iou:.6f}")
        print(f"Mean Dice: {mean_dice:.6f}")
        print(f"Delta IoU: {delta_iou:+.6f}")
        print(f"Time:      {wall_sec:.2f}s")

    summary_path = EXP / "ablation_summary.csv"

    with open(
        summary_path, "w",
        newline="", encoding="utf-8"
    ) as f:

        writer = csv.DictWriter(
            f, fieldnames=list(summary[0].keys())
        )

        writer.writeheader()
        writer.writerows(summary)

    detail_path = EXP / "ablation_per_image.csv"

    with open(
        detail_path, "w",
        newline="", encoding="utf-8"
    ) as f:

        writer = csv.DictWriter(
            f, fieldnames=list(all_rows[0].keys())
        )

        writer.writeheader()
        writer.writerows(all_rows)

    with open(
        EXP / "experiment_log.csv",
        "a", newline="", encoding="utf-8"
    ) as f:

        csv.writer(f).writerows(log_rows)

    print("\n" + "=" * 65)
    print("ABLATION STUDIES COMPLETED")
    print("Experiments:", len(summary))
    print("Image evaluations:", len(all_rows))
    print("Saved:", summary_path)
    print("Saved:", detail_path)
    print("=" * 65)

    for row in summary:

        print(
            f"{row['experiment_id']} | "
            f"{row['experiment']:25s} | "
            f"IoU={row['mean_iou']:.4f} | "
            f"Delta={row['delta_iou']:+.4f}"
        )


if __name__ == "__main__":
    main()
