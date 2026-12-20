"""Compare classical edge detectors and boundary metrics on the development split."""

import csv
import json
import time
import cv2
import numpy as np

from datetime import date
from pathlib import Path
from uuid import uuid4
from scipy import ndimage as ndi

from src.data import discover_pairs, split_dev_test
from src.data import load_image, load_mask
from src.metrics import iou, dice

from src.run_stage_comparisons import log_transform
from src.run_frequency_comparison import frequency_filter


SEED = 42


def edge_response(image, method):
    """Compute continuous edge magnitude using replicate border padding.

    Uses ``cv2.BORDER_REPLICATE`` and ``cv2.CV_32F`` precision across all
    operators (Roberts, Prewitt, Sobel 3x3, Laplacian ksize=1, and LoG with
    5x5 Gaussian sigma=1.0 followed by Laplacian ksize=1).

    Args:
        image: 2D grayscale image array.
        method: One of ``'roberts'``, ``'prewitt'``, ``'sobel'``,
            ``'laplacian'``, or ``'log'``.

    Returns:
        2D float32 non-negative edge response magnitude array.

    Raises:
        ValueError: If ``method`` is not recognized.
    """

    img = image.astype(np.float32)
    border = cv2.BORDER_REPLICATE

    if method == "roberts":

        kx = np.array([
            [1, 0],
            [0, -1]
        ], dtype=np.float32)

        ky = np.array([
            [0, 1],
            [-1, 0]
        ], dtype=np.float32)

    elif method == "prewitt":

        kx = np.array([
            [-1, 0, 1],
            [-1, 0, 1],
            [-1, 0, 1]
        ], dtype=np.float32)

        ky = np.array([
            [-1, -1, -1],
            [0, 0, 0],
            [1, 1, 1]
        ], dtype=np.float32)

    elif method == "sobel":

        gx = cv2.Sobel(
            img, cv2.CV_32F,
            1, 0, ksize=3,
            borderType=border
        )

        gy = cv2.Sobel(
            img, cv2.CV_32F,
            0, 1, ksize=3,
            borderType=border
        )

        return cv2.magnitude(gx, gy)

    elif method == "laplacian":

        lap = cv2.Laplacian(
            img,
            cv2.CV_32F,
            ksize=1,
            borderType=border
        )

        return np.abs(lap)

    elif method == "log":

        blurred = cv2.GaussianBlur(
            img,
            (5, 5),
            sigmaX=1.0,
            borderType=border
        )

        lap = cv2.Laplacian(
            blurred,
            cv2.CV_32F,
            ksize=1,
            borderType=border
        )

        return np.abs(lap)

    else:
        raise ValueError(method)

    gx = cv2.filter2D(
        img, cv2.CV_32F, kx,
        borderType=border
    )

    gy = cv2.filter2D(
        img, cv2.CV_32F, ky,
        borderType=border
    )

    return cv2.magnitude(gx, gy)


def detect_edges(image, method):
    """Detect binary edges by min-max normalizing ``edge_response`` and applying Otsu.

    Returns an all-False boolean mask if the response image is constant.

    Args:
        image: 2D grayscale image array.
        method: Edge operator name accepted by ``edge_response``.

    Returns:
        2D boolean edge map with the same shape as ``image``.
    """

    response = edge_response(image, method)

    if response.max() == response.min():

        return np.zeros(
            image.shape, dtype=bool
        )

    normalized = cv2.normalize(
        response,
        None,
        0,
        255,
        cv2.NORM_MINMAX
    ).astype(np.uint8)

    _, binary = cv2.threshold(
        normalized,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    return binary > 0


def ground_truth_boundary(mask):
    """Extract 1-pixel inner object boundary via 3x3 erosion with zero border padding.

    Args:
        mask: 2D binary/boolean foreground mask.

    Returns:
        2D boolean mask containing foreground pixels removed by erosion.
    """

    mask = (mask > 0).astype(np.uint8)

    kernel = np.ones(
        (3, 3), dtype=np.uint8
    )

    eroded = cv2.erode(
        mask,
        kernel,
        borderType=cv2.BORDER_CONSTANT,
        borderValue=0
    )

    return (mask > 0) & (eroded == 0)


def boundary_metrics(pred, gt, tolerance=2):
    """Compute distance-tolerant boundary precision, recall, and F1 score.

    Uses Euclidean distance transforms to determine whether predicted and
    ground-truth boundary pixels lie within ``tolerance`` pixels of each other.

    Args:
        pred: 2D predicted boolean/binary boundary mask.
        gt: 2D ground-truth boolean/binary boundary mask.
        tolerance: Maximum Euclidean pixel distance counted as a match.

    Returns:
        Tuple ``(precision, recall, f1)`` of floats in ``[0.0, 1.0]``.
    """

    pred = pred.astype(bool)
    gt = gt.astype(bool)

    if not pred.any() and not gt.any():
        return 1.0, 1.0, 1.0

    if not pred.any() or not gt.any():
        return 0.0, 0.0, 0.0

    distance_to_gt = ndi.distance_transform_edt(
        ~gt
    )

    distance_to_pred = ndi.distance_transform_edt(
        ~pred
    )

    precision = np.mean(
        distance_to_gt[pred] <= tolerance
    )

    recall = np.mean(
        distance_to_pred[gt] <= tolerance
    )

    if precision + recall == 0:

        f1 = 0.0

    else:

        f1 = (
            2 * precision * recall
            / (precision + recall)
        )

    return float(precision), float(recall), float(f1)


def edges_to_mask(edges):
    """Reconstruct a solid binary mask from edges via close, fill-holes, and open.

    Uses a 3x3 elliptical structuring element with OpenCV default border
    handling for closing/opening and 4-connected ``binary_fill_holes``.

    Args:
        edges: 2D boolean/binary edge map.

    Returns:
        2D boolean reconstructed foreground mask.
    """

    binary = edges.astype(np.uint8)

    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (3, 3)
    )

    closed = cv2.morphologyEx(
        binary,
        cv2.MORPH_CLOSE,
        kernel
    )

    filled = ndi.binary_fill_holes(
        closed > 0
    )

    opened = cv2.morphologyEx(
        filled.astype(np.uint8),
        cv2.MORPH_OPEN,
        kernel
    )

    return opened > 0


def main():
    """Benchmark all five edge detectors on the 463-image development split."""

    pairs = discover_pairs("data/raw")
    dev, _ = split_dev_test(pairs)

    with open(
        "experiments/baselines_dev.csv",
        newline=""
    ) as f:

        expected = {
            (r["organ"], r["image"])
            for r in csv.DictReader(f)
        }

    actual = {
        (r["organ"], r["image"].name)
        for r in dev
    }

    if len(dev) != 463 or actual != expected:
        raise ValueError("Development split mismatch")

    methods = [
        "roberts",
        "prewitt",
        "sobel",
        "laplacian",
        "log"
    ]

    results = []

    Path("experiments").mkdir(exist_ok=True)

    print("Development images:", len(dev))
    print("Configurations:", len(methods))
    print("Starting edge comparisons...\n")

    for method in methods:

        run_id = uuid4().hex[:12]

        precision_scores = []
        recall_scores = []
        f1_scores = []
        iou_scores = []
        dice_scores = []

        details = []
        elapsed = 0

        for pair in dev:

            gray = load_image(
                pair["image"], "gray"
            )

            gt = load_mask(pair["mask"])

            start = time.perf_counter()

            enhanced = log_transform(gray)

            filtered = frequency_filter(
                enhanced,
                "ideal",
                60,
                "lowpass"
            )

            edges = detect_edges(
                filtered, method
            )

            pred = edges_to_mask(edges)

            duration = (
                time.perf_counter() - start
            )

            elapsed += duration

            gt_edges = ground_truth_boundary(gt)

            precision, recall, f1 = boundary_metrics(
                edges,
                gt_edges,
                tolerance=2
            )

            iou_value = iou(pred, gt)
            dice_value = dice(pred, gt)

            precision_scores.append(precision)
            recall_scores.append(recall)
            f1_scores.append(f1)
            iou_scores.append(iou_value)
            dice_scores.append(dice_value)

            details.append([
                pair["organ"],
                pair["image"].name,
                precision,
                recall,
                f1,
                iou_value,
                dice_value,
                duration
            ])

        mean_precision = float(
            np.mean(precision_scores)
        )

        mean_recall = float(
            np.mean(recall_scores)
        )

        mean_f1 = float(np.mean(f1_scores))
        mean_iou = float(np.mean(iou_scores))
        mean_dice = float(np.mean(dice_scores))
        std_iou = float(np.std(iou_scores))

        results.append([
            run_id,
            method,
            mean_precision,
            mean_recall,
            mean_f1,
            mean_iou,
            std_iou,
            mean_dice,
            elapsed / len(dev),
            len(dev)
        ])

        with open(
            f"experiments/{run_id}_dev.csv",
            "w", newline=""
        ) as f:

            writer = csv.writer(f)

            writer.writerow([
                "organ",
                "image",
                "boundary_precision",
                "boundary_recall",
                "boundary_f1",
                "iou",
                "dice",
                "sec"
            ])

            writer.writerows(details)

        params = {
            "enhancement": "log",
            "frequency_filter": "ideal_lowpass",
            "cutoff": 60,
            "sharpening": "none",
            "edge_detector": method,
            "edge_threshold": "otsu",
            "boundary_tolerance": 2,
            "closing": 3,
            "fill_holes": True,
            "opening": 3,
            "mean_boundary_f1": mean_f1,
            "log_sigma": (
                1.0 if method == "log" else None
            )
        }

        with open(
            "experiments/experiment_log.csv",
            "a", newline=""
        ) as f:

            csv.writer(f).writerow([
                run_id,
                date.today(),
                "Donia",
                "edge_study",
                "edge_detection",
                method,
                json.dumps(params),
                SEED,
                elapsed,
                mean_iou
            ])

        print(
            f"{method:12s} | "
            f"Precision: {mean_precision:.4f} | "
            f"Recall: {mean_recall:.4f} | "
            f"Boundary F1: {mean_f1:.4f} | "
            f"IoU: {mean_iou:.4f} | "
            f"Dice: {mean_dice:.4f}",
            flush=True
        )

    results.sort(
        key=lambda r: r[4],
        reverse=True
    )

    with open(
        "experiments/edge_comparison.csv",
        "w", newline=""
    ) as f:

        writer = csv.writer(f)

        writer.writerow([
            "run_id",
            "method",
            "mean_boundary_precision",
            "mean_boundary_recall",
            "mean_boundary_f1",
            "mean_iou",
            "std_iou",
            "mean_dice",
            "mean_time_sec",
            "n_images"
        ])

        writer.writerows(results)

    best_boundary = max(
        results, key=lambda r: r[4]
    )

    best_segmentation = max(
        results, key=lambda r: r[5]
    )

    print("\nBEST EDGE DETECTOR:")
    print("Method:", best_boundary[1])
    print("Boundary F1:", best_boundary[4])

    print("\nBEST EDGE-BASED SEGMENTATION:")
    print("Method:", best_segmentation[1])
    print("Mean IoU:", best_segmentation[5])

    print("\nExperiment completed successfully.")


if __name__ == "__main__":
    main()
