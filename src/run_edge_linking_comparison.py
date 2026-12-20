"""Evaluate morphological edge linking configurations on Prewitt dev edges."""

import csv
import json
import time

from pathlib import Path
from datetime import date
from uuid import uuid4

import cv2
import numpy as np
from scipy import ndimage as ndi

from src.data import (
    discover_pairs,
    split_dev_test,
    load_image,
    load_mask
)

from src.metrics import iou, dice
from src.segmentation import link_edges

from src.run_stage_comparisons import log_transform
from src.run_frequency_comparison import frequency_filter

from src.run_edge_comparison import (
    detect_edges,
    ground_truth_boundary,
    boundary_metrics
)


EXP = Path("experiments")
AUTHOR = "Donia"
SEED = 42


def component_count(mask):
    """Count 8-connected foreground components in a binary mask.

    Args:
        mask: 2D binary/boolean array.

    Returns:
        Integer number of 8-connected foreground components.
    """

    _, count = ndi.label(
        mask,
        structure=np.ones((3, 3))
    )

    return int(count)


def reconstruct_mask(edges):
    """Fill holes in linked edges and apply a 3x3 elliptical opening.

    Args:
        edges: 2D boolean/binary edge map.

    Returns:
        2D boolean reconstructed foreground mask.
    """

    filled = ndi.binary_fill_holes(edges)

    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (3, 3)
    )

    opened = cv2.morphologyEx(
        filled.astype(np.uint8),
        cv2.MORPH_OPEN,
        kernel
    )

    return opened > 0


def save_csv(path, rows):
    """Write a non-empty sequence of dicts to a UTF-8 CSV file.

    Args:
        path: Output CSV file path.
        rows: Non-empty sequence of dicts sharing header keys.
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
    """Compare unlinked and closing-linked Prewitt edges on the 463 dev images."""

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

    configurations = [
        ("none", 1, "none")
    ]

    for size in [3, 5, 7]:

        for shape in ["square", "ellipse"]:

            configurations.append(
                ("closing", size, shape)
            )

    summary = []

    for method, size, shape in configurations:

        print(f"\nEvaluating: {method}, {size}, {shape}")

        run_id = (
            f"edge_linking_{method}_{size}_"
            f"{shape}_{uuid4().hex[:8]}"
        )

        rows = []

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

            edges = detect_edges(filtered, "prewitt")

            if method == "none":

                linked = edges.copy()

            else:

                linked = link_edges(
                    edges,
                    size=size,
                    shape=shape
                )

            mask = reconstruct_mask(linked)

            elapsed = time.perf_counter() - start

            precision, recall, f1 = boundary_metrics(
                linked,
                gt_boundary,
                tolerance=2
            )

            rows.append({
                "organ": record["organ"],
                "image": record["image"].name,
                "boundary_precision": precision,
                "boundary_recall": recall,
                "boundary_f1": f1,
                "components_before": component_count(edges),
                "components_after": component_count(linked),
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
            "kernel_size": size,
            "kernel_shape": shape,
            "run_id": run_id,
            "images": len(rows)
        }

        for key in [
            "boundary_precision",
            "boundary_recall",
            "boundary_f1",
            "components_before",
            "components_after",
            "iou",
            "dice"
        ]:

            result[f"mean_{key}"] = float(
                np.mean([r[key] for r in rows])
            )

        result["total_processing_sec"] = sum(
            r["sec"] for r in rows
        )

        summary.append(result)

        params = {
            "detector": "prewitt",
            "enhancement": "log",
            "frequency_filter": "ideal_lowpass",
            "cutoff": 60,
            "linking": method,
            "kernel_size": size,
            "kernel_shape": shape,
            "ellipse_definition": "discrete_disk",
            "linking_padding": "zero",
            "boundary_tolerance": 2,
            "hole_filling": True,
            "final_opening": "ellipse_3"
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
                "edge_linking_study",
                "edge_linking",
                method,
                json.dumps(params),
                SEED,
                result["total_processing_sec"],
                result["mean_iou"]
            ])

        print(
            f"Components before: "
            f"{result['mean_components_before']:.2f}"
        )

        print(
            f"Components after: "
            f"{result['mean_components_after']:.2f}"
        )

        print(
            f"Boundary F1: "
            f"{result['mean_boundary_f1']:.4f}"
        )

        print(f"IoU: {result['mean_iou']:.4f}")
        print(f"Dice: {result['mean_dice']:.4f}")

    summary.sort(
        key=lambda r: r["mean_iou"],
        reverse=True
    )

    save_csv(
        EXP / "edge_linking_comparison.csv",
        summary
    )

    print("\nBest configuration by IoU:")
    print(summary[0])

    print("\nEdge linking comparison completed.")
    print("Test set was not evaluated.")


if __name__ == "__main__":
    main()