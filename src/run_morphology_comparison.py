"""Compare binary morphological post-processing operations on the dev split."""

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

from src.run_threshold_comparison import (
    preprocess,
    apply_threshold
)


SEED = 42


def create_kernel(size, shape):
    """Build a uint8 binary structuring element of shape ``'square'`` or ``'ellipse'``.

    Args:
        size: Side length of the structuring element in pixels.
        shape: Either ``'square'`` or ``'ellipse'``.

    Returns:
        2D uint8 structuring element array of shape ``(size, size)``.

    Raises:
        ValueError: If ``shape`` is not ``'square'`` or ``'ellipse'``.
    """

    if shape == "square":

        return np.ones(
            (size, size),
            dtype=np.uint8
        )

    if shape == "ellipse":

        return cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (size, size)
        )

    raise ValueError(shape)


def remove_small_objects(mask, min_area):
    """Remove 8-connected foreground components with pixel area below ``min_area``.

    Args:
        mask: 2D binary/boolean foreground mask.
        min_area: Minimum pixel area required to retain a component.

    Returns:
        2D boolean mask with small foreground components removed.
    """

    structure = np.ones(
        (3, 3), dtype=np.uint8
    )

    labels, count = ndi.label(
        mask,
        structure=structure
    )

    areas = np.bincount(labels.ravel())

    keep = areas >= min_area

    keep[0] = False

    return keep[labels]


def apply_morphology(
    mask,
    method,
    size=3,
    shape="square",
    min_area=20
):
    """Apply the selected binary morphological post-processing operation.

    Uses OpenCV default border handling for erosion/dilation/opening/closing
    and 4-connected ``scipy.ndimage.binary_fill_holes`` for hole filling.

    Args:
        mask: 2D binary/boolean foreground mask.
        method: One of ``'none'``, ``'fill_holes'``, ``'remove_small_objects'``,
            ``'erosion'``, ``'dilation'``, ``'opening'``, ``'closing'``,
            ``'open_close'``, or ``'close_open'``.
        size: Structuring element side length in pixels.
        shape: Structuring element shape (``'square'`` or ``'ellipse'``).
        min_area: Minimum pixel area for ``'remove_small_objects'``.

    Returns:
        2D boolean post-processed mask.

    Raises:
        ValueError: If ``method`` is not recognized.
    """

    if method == "none":

        return mask.copy().astype(bool)

    if method == "fill_holes":

        return ndi.binary_fill_holes(mask)

    if method == "remove_small_objects":

        return remove_small_objects(
            mask, min_area
        )

    binary = mask.astype(np.uint8)

    kernel = create_kernel(
        size, shape
    )

    if method == "erosion":

        result = cv2.erode(
            binary, kernel
        )

    elif method == "dilation":

        result = cv2.dilate(
            binary, kernel
        )

    elif method == "opening":

        result = cv2.morphologyEx(
            binary,
            cv2.MORPH_OPEN,
            kernel
        )

    elif method == "closing":

        result = cv2.morphologyEx(
            binary,
            cv2.MORPH_CLOSE,
            kernel
        )

    elif method == "open_close":

        opened = cv2.morphologyEx(
            binary,
            cv2.MORPH_OPEN,
            kernel
        )

        result = cv2.morphologyEx(
            opened,
            cv2.MORPH_CLOSE,
            kernel
        )

    elif method == "close_open":

        closed = cv2.morphologyEx(
            binary,
            cv2.MORPH_CLOSE,
            kernel
        )

        result = cv2.morphologyEx(
            closed,
            cv2.MORPH_OPEN,
            kernel
        )

    else:
        raise ValueError(method)

    return result > 0


def main():
    """Benchmark all morphological configurations on cached Otsu dev masks."""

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

        raise ValueError(
            "Development split mismatch"
        )

    configurations = [
        ("opening", 3, "square", 0),
        ("none", 0, "none", 0)
    ]

    methods = [
        "erosion",
        "dilation",
        "opening",
        "closing",
        "open_close",
        "close_open"
    ]

    for method in methods:

        for size in [3, 5, 7]:

            for shape in [
                "square",
                "ellipse"
            ]:

                config = (
                    method,
                    size,
                    shape,
                    0
                )

                if config not in configurations:

                    configurations.append(config)

    configurations.append(
        ("fill_holes", 0, "none", 0)
    )

    for min_area in [10, 20, 50, 100]:

        configurations.append(
            (
                "remove_small_objects",
                0,
                "none",
                min_area
            )
        )

    results = []

    Path("experiments").mkdir(
        exist_ok=True
    )

    print("Development images:", len(dev))
    print("Configurations:", len(configurations))
    print("Starting morphology comparisons...\n")

    # Cache the fixed preprocessing stage
    # so it is not repeated 42 times.

    cached_images = []

    print("Preparing threshold masks...")

    for pair in dev:

        gray = load_image(
            pair["image"], "gray"
        )

        gt = load_mask(pair["mask"])

        start = time.perf_counter()

        processed = preprocess(gray)

        binary = apply_threshold(
            processed,
            "otsu"
        )

        preprocessing_time = (
            time.perf_counter() - start
        )

        cached_images.append((
            pair,
            binary,
            gt,
            preprocessing_time
        ))

    print("Threshold masks ready.\n")

    for method, size, shape, min_area in configurations:

        run_id = uuid4().hex[:12]

        iou_scores = []
        dice_scores = []

        details = []

        elapsed = 0
        morphology_elapsed = 0

        for pair, binary, gt, prep_time in cached_images:

            start = time.perf_counter()

            pred = apply_morphology(
                binary,
                method,
                size,
                shape,
                min_area
            )

            morph_time = (
                time.perf_counter() - start
            )

            duration = prep_time + morph_time

            elapsed += duration
            morphology_elapsed += morph_time

            iou_value = iou(pred, gt)
            dice_value = dice(pred, gt)

            iou_scores.append(iou_value)
            dice_scores.append(dice_value)

            details.append([
                pair["organ"],
                pair["image"].name,
                iou_value,
                dice_value,
                duration,
                morph_time
            ])

        mean_iou = float(np.mean(iou_scores))
        std_iou = float(np.std(iou_scores))
        mean_dice = float(np.mean(dice_scores))

        # Confirm the reference pipeline is unchanged.

        if (
            method == "opening"
            and size == 3
            and shape == "square"
        ):

            reference = 0.4341219792843268

            if not np.isclose(
                mean_iou,
                reference,
                atol=1e-6,
                rtol=0
            ):

                raise RuntimeError(
                    "Reference mismatch. "
                    f"Expected {reference}, "
                    f"got {mean_iou}"
                )

            print(
                "Reference validation passed."
            )

        results.append([
            run_id,
            method,
            size,
            shape,
            min_area,
            mean_iou,
            std_iou,
            mean_dice,
            elapsed / len(dev),
            morphology_elapsed / len(dev),
            len(dev)
        ])

        with open(
            f"experiments/{run_id}_dev.csv",
            "w",
            newline=""
        ) as f:

            writer = csv.writer(f)

            writer.writerow([
                "organ",
                "image",
                "iou",
                "dice",
                "sec",
                "morphology_sec"
            ])

            writer.writerows(details)

        params = {
            "enhancement": "log",
            "frequency_filter": "ideal_lowpass",
            "cutoff": 60,
            "sharpening": "sobel",
            "strength": 1.0,
            "threshold": "otsu",
            "morphology": method,
            "kernel_size": size,
            "kernel_shape": shape,
            "min_area": min_area,
            "iterations": 1,
            "border": "opencv_default",
            "component_connectivity": 8,
            "hole_fill_connectivity": 4,
            "cached_preprocessing": True,
            "timing": "preprocessing_plus_morphology"
        }

        with open(
            "experiments/experiment_log.csv",
            "a",
            newline=""
        ) as f:

            csv.writer(f).writerow([
                run_id,
                date.today(),
                "Donia",
                "morphology_study",
                "morphology",
                method,
                json.dumps(params),
                SEED,
                elapsed,
                mean_iou
            ])

        print(
            f"{method:22s} | "
            f"Size: {size} | "
            f"Shape: {shape:7s} | "
            f"Area: {min_area:3d} | "
            f"IoU: {mean_iou:.4f} | "
            f"STD: {std_iou:.4f} | "
            f"Dice: {mean_dice:.4f}",
            flush=True
        )

    results.sort(
        key=lambda r: r[5],
        reverse=True
    )

    with open(
        "experiments/morphology_comparison.csv",
        "w",
        newline=""
    ) as f:

        writer = csv.writer(f)

        writer.writerow([
            "run_id",
            "method",
            "kernel_size",
            "kernel_shape",
            "min_area",
            "mean_iou",
            "std_iou",
            "mean_dice",
            "mean_time_sec",
            "mean_morphology_time_sec",
            "n_images"
        ])

        writer.writerows(results)

    print("\nBEST CONFIGURATION PER METHOD:")

    all_methods = [
        "none",
        "erosion",
        "dilation",
        "opening",
        "closing",
        "open_close",
        "close_open",
        "fill_holes",
        "remove_small_objects"
    ]

    for method in all_methods:

        group = [
            r for r in results
            if r[1] == method
        ]

        best = max(
            group,
            key=lambda r: r[5]
        )

        print(
            f"{method:22s} | "
            f"Size: {best[2]} | "
            f"Shape: {best[3]:7s} | "
            f"Area: {best[4]:3d} | "
            f"IoU: {best[5]:.4f}"
        )

    best = results[0]

    print("\nBEST MORPHOLOGY CONFIGURATION:")
    print("Method:", best[1])
    print("Kernel size:", best[2])
    print("Kernel shape:", best[3])
    print("Minimum area:", best[4])
    print("Mean IoU:", best[5])
    print("Mean Dice:", best[7])

    print("\nExperiment completed successfully.")


if __name__ == "__main__":
    main()
