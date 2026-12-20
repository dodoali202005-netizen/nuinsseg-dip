
"""Evaluate the frozen pipeline on the MoNuSeg test dataset."""

import csv
import hashlib
import json
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import numpy as np

from src.data import load_image
from src.metrics import iou, dice
from src.baselines import trivial_baseline, simple_baseline
from src.optimize_pipelines import run_candidate

ROOT = Path(__file__).resolve().parents[1]

DATA = ROOT / "data/external/MoNuSeg"
OUT = ROOT / "experiments/bonus"
MASKS = DATA / "generated_masks"

CONFIG = ROOT / "configs/pipeline_final.json"


def xml_to_mask(xml_path, shape):
    """Rasterize annotated nuclei polygons into a binary mask."""

    root = ET.parse(xml_path).getroot()
    mask = np.zeros(shape, dtype=np.uint8)
    count = 0

    for region in root.findall(".//Region"):

        if region.get("NegativeROA", "0") != "0":
            raise ValueError(
                f"Unexpected negative region: {xml_path}"
            )

        vertices = region.findall("./Vertices/Vertex")

        points = np.array([
            [float(v.attrib["X"]), float(v.attrib["Y"])]
            for v in vertices
        ])

        if len(points) < 3:
            raise ValueError(
                f"Invalid polygon: {xml_path}"
            )

        points = np.rint(points).astype(np.int32)

        cv2.fillPoly(mask, [points], 255)

        count += 1

    assert count > 0
    assert np.any(mask)

    return mask.astype(bool), count


def save_csv(path, rows):
    """Save a list of result dictionaries."""

    with path.open(
        "w", newline="", encoding="utf-8"
    ) as f:

        writer = csv.DictWriter(
            f, fieldnames=rows[0].keys()
        )

        writer.writeheader()
        writer.writerows(rows)


def main():
    """Evaluate all external images without parameter tuning."""

    OUT.mkdir(parents=True, exist_ok=True)
    MASKS.mkdir(parents=True, exist_ok=True)

    original_hash = hashlib.sha256(
        CONFIG.read_bytes()
    ).hexdigest()

    config = json.loads(CONFIG.read_text())

    images = sorted(DATA.rglob("*.tif"))
    annotations = sorted(DATA.rglob("*.xml"))

    assert len(images) == 14
    assert len(annotations) == 14

    assert len({p.stem for p in images}) == 14
    assert len({p.stem for p in annotations}) == 14

    assert {p.stem for p in images} == {
        p.stem for p in annotations
    }

    xml_map = {
        p.stem: p for p in annotations
    }

    rows = []

    for index, path in enumerate(images, 1):

        gray = load_image(path, "gray")

        assert gray.shape == (1000, 1000)

        gt, true_count = xml_to_mask(
            xml_map[path.stem], gray.shape
        )

        saved = cv2.imwrite(
            str(MASKS / f"{path.stem}.png"),
            gt.astype(np.uint8) * 255
        )

        assert saved

        for method in [
            "trivial_t127",
            "otsu_open3",
            "frozen_C"
        ]:

            start = time.perf_counter()

            if method == "trivial_t127":
                pred = trivial_baseline(gray)

            elif method == "otsu_open3":
                pred = simple_baseline(gray)

            else:
                stages, measurements = run_candidate(
                    gray, "C", config.copy()
                )
                pred = stages["mask"]

            elapsed = (
                time.perf_counter() - start
            ) * 1000

            pred = np.asarray(pred).astype(bool)

            assert pred.shape == gt.shape

            _, labels = cv2.connectedComponents(
                pred.astype(np.uint8),
                connectivity=8
            )

            pred_count = int(labels.max())

            rows.append({
                "image": path.name,
                "method": method,
                "height": gray.shape[0],
                "width": gray.shape[1],
                "iou": float(iou(pred, gt)),
                "dice": float(dice(pred, gt)),
                "true_count": true_count,
                "predicted_count": pred_count,
                "absolute_count_error": abs(
                    pred_count - true_count
                ),
                "runtime_ms": elapsed
            })

        print(
            f"Processed {index}/14 | "
            f"IoU: {rows[-1]['iou']:.4f} | "
            f"Dice: {rows[-1]['dice']:.4f} | "
            f"Nuclei: {true_count}",
            flush=True
        )

    summary = []

    for method in [
        "trivial_t127",
        "otsu_open3",
        "frozen_C"
    ]:

        selected = [
            r for r in rows
            if r["method"] == method
        ]

        scores = [r["iou"] for r in selected]

        summary.append({
            "dataset": "MoNuSeg",
            "method": method,
            "images": len(selected),
            "mean_iou": float(np.mean(scores)),
            "std_iou": float(np.std(scores)),
            "best_iou": float(np.max(scores)),
            "worst_iou": float(np.min(scores)),
            "mean_dice": float(np.mean([
                r["dice"] for r in selected
            ])),
            "count_mae": float(np.mean([
                r["absolute_count_error"]
                for r in selected
            ])),
            "mean_runtime_ms": float(np.mean([
                r["runtime_ms"] for r in selected
            ]))
        })

    assert len(rows) == 42

    assert hashlib.sha256(
        CONFIG.read_bytes()
    ).hexdigest() == original_hash

    save_csv(
        OUT / "external_per_image.csv", rows
    )

    save_csv(
        OUT / "external_summary.csv", summary
    )

    print("\n--- EXTERNAL EVALUATION ---")

    for row in summary:
        for key, value in row.items():
            print(f"{key}: {value}")
        print()

    print("PASS: All 14 images evaluated")
    print("PASS: Frozen configuration unchanged")
    print("PASS: No parameter tuning")
    print("Results saved successfully")


if __name__ == "__main__":
    main()
