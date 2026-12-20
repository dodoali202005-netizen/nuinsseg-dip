"""Compare spatial correlation and frequency-domain correlation on the dev split."""

import csv
import time
from pathlib import Path

import cv2
import numpy as np

from src.data import (
    discover_pairs,
    split_dev_test,
    load_image,
    load_mask
)

from src.enhancement import correlate
from src.frequency import frequency_correlate
from src.metrics import mse, psnr_from_mse, iou, dice

from src.run_stage_comparisons import log_transform
from src.run_sharpening_comparison import sharpen
from src.run_threshold_comparison import apply_threshold
from src.run_morphology_comparison import apply_morphology


EXP = Path("experiments")
EXP.mkdir(exist_ok=True)


def create_kernel(method, size):
    """Build a normalized 2D mean or Gaussian smoothing kernel.

    Args:
        method: ``'mean'`` or ``'gaussian'``.
        size: Positive odd kernel side length in pixels.

    Returns:
        2D float64 kernel array of shape ``(size, size)`` summing to ``1.0``.

    Raises:
        ValueError: If ``method`` is neither ``'mean'`` nor ``'gaussian'``.
    """

    if method == "mean":
        return np.ones((size, size)) / size**2

    if method == "gaussian":
        g = cv2.getGaussianKernel(size, 0)
        return g @ g.T

    raise ValueError(method)


def to_uint8(image):
    """Round a float array (stabilized at 9 decimals) and clip to uint8 ``[0, 255]``.

    Args:
        image: Floating-point 2D image array.

    Returns:
        2D uint8 array with values in ``[0, 255]``.
    """

    # Stabilize numerical differences around rounding ties
    return np.clip(
        np.rint(np.round(image, 9)),
        0,
        255
    ).astype(np.uint8)


def segment(image):
    """Segment a filtered grayscale image via Sobel, Otsu, and 5x5 elliptical erosion.

    Args:
        image: 2D uint8 grayscale image with intensities in ``[0, 255]``.

    Returns:
        2D boolean foreground nuclei mask.
    """

    image = sharpen(image, "sobel", 1.0)

    mask = apply_threshold(image, "otsu")

    return apply_morphology(
        mask,
        "erosion",
        size=5,
        shape="ellipse"
    )


def save_csv(path, rows):
    """Write a non-empty sequence of dicts to a UTF-8 CSV file.

    Args:
        path: Output CSV file path.
        rows: Non-empty sequence of dicts sharing header column names.
    """

    with open(
        path,
        "w",
        newline="",
        encoding="utf-8"
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(rows[0].keys())
        )

        writer.writeheader()
        writer.writerows(rows)


def main():
    """Verify spatial vs. frequency equivalence for mean/Gaussian kernels on dev."""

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

    summary = []

    for method in ["mean", "gaussian"]:

        for size in [3, 5, 7]:

            print(f"\nFilter: {method}, size: {size}")

            kernel = create_kernel(method, size)

            rows = []

            for index, record in enumerate(dev, start=1):

                gray = load_image(record["image"], "gray")
                gt = load_mask(record["mask"])

                enhanced = log_transform(gray)

                # Alternate execution order for fairer timing
                if index % 2 == 0:

                    start = time.perf_counter()
                    spatial = correlate(enhanced, kernel)
                    spatial_sec = time.perf_counter() - start

                    start = time.perf_counter()
                    frequency = frequency_correlate(
                        enhanced, kernel
                    )
                    frequency_sec = time.perf_counter() - start

                else:

                    start = time.perf_counter()
                    frequency = frequency_correlate(
                        enhanced, kernel
                    )
                    frequency_sec = time.perf_counter() - start

                    start = time.perf_counter()
                    spatial = correlate(enhanced, kernel)
                    spatial_sec = time.perf_counter() - start

                difference = np.max(
                    np.abs(spatial - frequency)
                )

                raw_mse = mse(spatial, frequency)

                spatial_u8 = to_uint8(spatial)
                frequency_u8 = to_uint8(frequency)

                pixel_mse = mse(
                    spatial_u8,
                    frequency_u8
                )

                spatial_mask = segment(spatial_u8)
                frequency_mask = segment(frequency_u8)

                rows.append({
                    "organ": record["organ"],
                    "image": record["image"].name,
                    "max_difference": difference,
                    "raw_mse": raw_mse,
                    "pixel_mse": pixel_mse,
                    "pixel_psnr": psnr_from_mse(pixel_mse),
                    "identical_pixels": np.array_equal(
                        spatial_u8, frequency_u8
                    ),
                    "identical_masks": np.array_equal(
                        spatial_mask, frequency_mask
                    ),
                    "spatial_sec": spatial_sec,
                    "frequency_sec": frequency_sec,
                    "spatial_iou": iou(spatial_mask, gt),
                    "frequency_iou": iou(frequency_mask, gt),
                    "spatial_dice": dice(spatial_mask, gt),
                    "frequency_dice": dice(frequency_mask, gt)
                })

                if index % 100 == 0:
                    print(f"Processed {index}/{len(dev)}")

            result = {
                "filter": method,
                "kernel_size": size,
                "images": len(rows),
                "max_difference": max(
                    r["max_difference"] for r in rows
                ),
                "mean_raw_mse": np.mean([
                    r["raw_mse"] for r in rows
                ]),
                "mean_pixel_mse": np.mean([
                    r["pixel_mse"] for r in rows
                ]),
                "identical_pixel_images": sum(
                    r["identical_pixels"] for r in rows
                ),
                "identical_segmentation_masks": sum(
                    r["identical_masks"] for r in rows
                ),
                "mean_spatial_sec": np.mean([
                    r["spatial_sec"] for r in rows
                ]),
                "mean_frequency_sec": np.mean([
                    r["frequency_sec"] for r in rows
                ]),
                "spatial_iou": np.mean([
                    r["spatial_iou"] for r in rows
                ]),
                "frequency_iou": np.mean([
                    r["frequency_iou"] for r in rows
                ]),
                "spatial_dice": np.mean([
                    r["spatial_dice"] for r in rows
                ]),
                "frequency_dice": np.mean([
                    r["frequency_dice"] for r in rows
                ])
            }

            summary.append(result)

            save_csv(
                EXP / f"spatial_frequency_{method}_{size}.csv",
                rows
            )

            print("Maximum difference:",
                  result["max_difference"])

            print("Identical pixel images:",
                  result["identical_pixel_images"])

            print("Identical segmentation masks:",
                  result["identical_segmentation_masks"])

            print("Spatial mean time:",
                  result["mean_spatial_sec"])

            print("Frequency mean time:",
                  result["mean_frequency_sec"])

            print("Spatial IoU:",
                  result["spatial_iou"])

            print("Frequency IoU:",
                  result["frequency_iou"])

    save_csv(
        EXP / "spatial_frequency_comparison.csv",
        summary
    )

    print("\nSpatial vs Frequency comparison completed.")
    print("Test set was not evaluated.")


if __name__ == "__main__":
    main()