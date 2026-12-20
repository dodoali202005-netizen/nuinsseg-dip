"""Evaluate frozen Pipeline C robustness across multi-seed noise conditions."""

import csv
import json
import time
from pathlib import Path
from datetime import date
from uuid import uuid4

import numpy as np

from src.data import load_image, load_mask, degrade
from src.metrics import iou, dice
from src import optimize_pipelines as opt


AUTHOR = "Donia"

EXP = Path("experiments")
EXP.mkdir(exist_ok=True)

CONFIG = Path("configs/pipeline_C_optimized.json")

SEEDS = [42, 123, 2026]

NOISE_LEVELS = {
    "gaussian": [5, 15, 25],
    "salt_pepper": [0.01, 0.03, 0.05]
}

LEVEL_NAMES = ["low", "medium", "high"]

CLEAN_IOU = 0.418696
CLEAN_DICE = 0.569795


def save_csv(path, rows):
    """Write a non-empty sequence of dicts to a UTF-8 CSV file.

    Args:
        path: Output CSV file path.
        rows: Non-empty sequence of dicts sharing header column names.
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


def main():
    """Run Gaussian and salt-and-pepper noise robustness across three seeds on dev."""

    config = json.loads(
        CONFIG.read_text(encoding="utf-8")
    )

    dev = opt.get_development()

    assert len(dev) == 463

    summary = []
    seed_results = []
    image_results = []
    log_rows = []

    print("=" * 65)
    print("NOISE ROBUSTNESS EVALUATION")
    print("Development images:", len(dev))
    print("Random seeds:", SEEDS)
    print("Test set will NOT be processed.")
    print("=" * 65)

    for noise_type, levels in NOISE_LEVELS.items():

        for level_name, level in zip(
            LEVEL_NAMES, levels
        ):

            seed_ious = []
            seed_dices = []
            all_ious = []
            all_dices = []

            for seed in SEEDS:

                run_id = uuid4().hex[:12]

                iou_scores = []
                dice_scores = []
                runtimes = []

                print(
                    f"\nNoise: {noise_type} | "
                    f"Level: {level_name} ({level}) | "
                    f"Seed: {seed}"
                )

                for index, record in enumerate(
                    dev, start=1
                ):

                    gray = load_image(
                        record["image"], "gray"
                    )

                    gt = load_mask(record["mask"])

                    image_seed = int(
                        np.random.SeedSequence(
                            [seed, index]
                        ).generate_state(1)[0]
                    )

                    noisy = degrade(
                        gray,
                        noise_type,
                        level,
                        seed=image_seed
                    )

                    start = time.perf_counter()

                    stages, measurements = (
                        opt.run_candidate(
                            noisy, "C", config
                        )
                    )

                    elapsed = (
                        time.perf_counter() - start
                    )

                    pred = stages["mask"]

                    score_iou = float(iou(pred, gt))
                    score_dice = float(dice(pred, gt))

                    iou_scores.append(score_iou)
                    dice_scores.append(score_dice)
                    runtimes.append(elapsed)

                    image_results.append({
                        "run_id": run_id,
                        "noise_type": noise_type,
                        "level_name": level_name,
                        "level": level,
                        "seed": seed,
                        "image_seed": image_seed,
                        "organ": record["organ"],
                        "image": Path(
                            record["image"]
                        ).name,
                        "iou": score_iou,
                        "dice": score_dice,
                        "runtime_ms": elapsed * 1000
                    })

                    if index % 100 == 0 or index == len(dev):

                        print(
                            f"  {index}/{len(dev)} images"
                        )

                mean_iou = float(np.mean(iou_scores))
                mean_dice = float(np.mean(dice_scores))

                seed_ious.append(mean_iou)
                seed_dices.append(mean_dice)

                all_ious.extend(iou_scores)
                all_dices.extend(dice_scores)

                total_sec = float(sum(runtimes))

                seed_results.append({
                    "run_id": run_id,
                    "noise_type": noise_type,
                    "level_name": level_name,
                    "level": level,
                    "seed": seed,
                    "images": len(dev),
                    "mean_iou": mean_iou,
                    "std_iou": float(np.std(iou_scores)),
                    "mean_dice": mean_dice,
                    "std_dice": float(np.std(dice_scores)),
                    "processing_sec": total_sec
                })

                log_rows.append([
                    run_id,
                    date.today().isoformat(),
                    AUTHOR,
                    "C",
                    "full",
                    "noise_robustness",
                    json.dumps({
                        "config": config,
                        "noise_type": noise_type,
                        "level": level,
                        "seed": seed,
                        "image_seed_rule":
                            "SeedSequence([seed,index])"
                    }, sort_keys=True),
                    seed,
                    total_sec,
                    mean_iou
                ])

                print(f"Mean IoU:  {mean_iou:.6f}")
                print(f"Mean Dice: {mean_dice:.6f}")

            mean_iou = float(np.mean(seed_ious))
            mean_dice = float(np.mean(seed_dices))

            summary.append({
                "noise_type": noise_type,
                "level_name": level_name,
                "level": level,
                "seeds": len(SEEDS),
                "images_per_seed": len(dev),
                "total_evaluations": len(all_ious),
                "mean_iou": mean_iou,
                "std_iou_across_seeds": float(
                    np.std(seed_ious)
                ),
                "std_iou_across_images": float(
                    np.std(all_ious)
                ),
                "mean_dice": mean_dice,
                "std_dice_across_seeds": float(
                    np.std(seed_dices)
                ),
                "std_dice_across_images": float(
                    np.std(all_dices)
                ),
                "clean_iou": CLEAN_IOU,
                "clean_dice": CLEAN_DICE,
                "delta_iou": mean_iou - CLEAN_IOU,
                "delta_dice": mean_dice - CLEAN_DICE
            })

    save_csv(
        EXP / "noise_robustness_summary.csv",
        summary
    )

    save_csv(
        EXP / "noise_robustness_per_seed.csv",
        seed_results
    )

    save_csv(
        EXP / "noise_robustness_per_image.csv",
        image_results
    )

    with open(
        EXP / "experiment_log.csv",
        "a", newline="", encoding="utf-8"
    ) as f:

        csv.writer(f).writerows(log_rows)

    print("\n" + "=" * 65)
    print("NOISE ROBUSTNESS COMPLETED")
    print("Noise conditions:", len(summary))
    print("Experiment runs:", len(seed_results))
    print("Image evaluations:", len(image_results))
    print("=" * 65)

    for row in summary:

        print(
            f"{row['noise_type']:15s} | "
            f"{row['level_name']:8s} | "
            f"IoU={row['mean_iou']:.4f} "
            f"+/- {row['std_iou_across_seeds']:.4f} | "
            f"Delta={row['delta_iou']:+.4f}"
        )


if __name__ == "__main__":
    main()
