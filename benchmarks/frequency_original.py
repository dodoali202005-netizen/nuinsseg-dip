"""Compare ideal, Butterworth, and Gaussian frequency-domain filters on dev set."""

import csv
import json
import time
import numpy as np

from datetime import date
from pathlib import Path
from uuid import uuid4

from src.data import discover_pairs, split_dev_test
from src.data import load_image, load_mask
from src.metrics import iou, dice

from src.run_stage_comparisons import log_transform, segment
from src.run_sharpening_comparison import sharpen


def frequency_mask(shape, method, cutoff, mode, order=2):
    """Construct a centered 2D radial low-pass or high-pass transfer function.

    Args:
        shape: ``(rows, cols)`` spatial shape of the frequency plane.
        method: One of ``'ideal'``, ``'butterworth'``, or ``'gaussian'``.
        cutoff: Radial cutoff frequency ``D0`` in DFT bins (must be positive
            for Butterworth and Gaussian filters).
        mode: Either ``'lowpass'`` or ``'highpass'`` (computed as ``1 - H``).
        order: Filter order for ``'butterworth'`` (default ``2``).

    Returns:
        2D float64 transfer function array with values in ``[0.0, 1.0]``.

    Raises:
        ValueError: If ``method`` or ``mode`` is not recognized.
    """

    rows, cols = shape

    u = np.arange(rows) - rows // 2
    v = np.arange(cols) - cols // 2

    U, V = np.meshgrid(u, v, indexing="ij")

    D = np.sqrt(U ** 2 + V ** 2)

    if method == "ideal":

        H = (D <= cutoff).astype(np.float64)

    elif method == "butterworth":

        H = 1 / (
            1 + (D / cutoff) ** (2 * order)
        )

    elif method == "gaussian":

        H = np.exp(
            -(D ** 2) / (2 * cutoff ** 2)
        )

    else:
        raise ValueError(method)

    if mode == "highpass":
        H = 1 - H

    elif mode != "lowpass":
        raise ValueError(mode)

    return H


def frequency_filter(
    image, method, cutoff, mode, order=2
):
    """Apply an unpadded 2D DFT low-pass or high-frequency-emphasis filter.

    Uses periodic wraparound DFT boundaries. When ``mode == 'highpass'``, adds
    the filtered high-pass response back to the original image (gain=1.0).

    Args:
        image: 2D grayscale image array with intensities in ``[0, 255]``.
        method: ``'none'``, ``'ideal'``, ``'butterworth'``, or ``'gaussian'``.
        cutoff: Radial cutoff frequency ``D0`` in DFT bins (ignored when
            ``method == 'none'``).
        mode: ``'lowpass'`` or ``'highpass'``.
        order: Butterworth filter order (default ``2``).

    Returns:
        2D uint8 filtered image clipped and rounded to ``[0, 255]``.
    """

    if method == "none":
        return image.copy()

    img = image.astype(np.float64)

    # Forward Fourier Transform
    F = np.fft.fft2(img)

    # Move low frequencies to the center
    F_shifted = np.fft.fftshift(F)

    # Construct frequency filter
    H = frequency_mask(
        img.shape,
        method,
        cutoff,
        mode,
        order
    )

    # Apply filter
    G = F_shifted * H

    # Inverse Fourier Transform
    restored = np.fft.ifft2(
        np.fft.ifftshift(G)
    ).real

    # High-frequency emphasis
    if mode == "highpass":

        restored = img + restored

    return np.rint(
        np.clip(restored, 0, 255)
    ).astype(np.uint8)


def main():
    """Benchmark 19 frequency filter configurations on the 463 dev images."""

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

    configurations = [
        ("none", "none", 0)
    ]

    for mode in ["lowpass", "highpass"]:

        for method in [
            "ideal",
            "butterworth",
            "gaussian"
        ]:

            for cutoff in [10, 30, 60]:

                configurations.append(
                    (method, mode, cutoff)
                )

    results = []

    Path("experiments").mkdir(exist_ok=True)

    print("Development images:", len(dev))
    print("Configurations:", len(configurations))
    print("Starting frequency comparisons...\n")

    for method, mode, cutoff in configurations:

        run_id = uuid4().hex[:12]

        scores = []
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
                method,
                cutoff,
                mode,
                order=2
            )

            sharpened = sharpen(
                filtered,
                "sobel",
                1.0
            )

            pred = segment(
                sharpened, "log"
            )

            duration = (
                time.perf_counter() - start
            )

            elapsed += duration

            score = iou(pred, gt)
            dscore = dice(pred, gt)

            scores.append(score)
            dice_scores.append(dscore)

            details.append([
                pair["organ"],
                pair["image"].name,
                score,
                dscore,
                duration
            ])

        mean_iou = float(np.mean(scores))
        std_iou = float(np.std(scores))
        mean_dice = float(np.mean(dice_scores))

        results.append([
            run_id,
            method,
            mode,
            cutoff,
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
                "iou",
                "dice",
                "sec"
            ])

            writer.writerows(details)

        params = {
            "enhancement": "log",
            "frequency_filter": method,
            "mode": mode,
            "cutoff": cutoff,
            "cutoff_units": "DFT bins",
            "butterworth_order": (
                2 if method == "butterworth"
                else None
            ),
            "highpass_emphasis_gain": (
                1.0 if mode == "highpass"
                else None
            ),
            "fft_padding": "none",
            "sharpening": "sobel",
            "strength": 1.0,
            "threshold": "otsu",
            "opening": 3
        }

        with open(
            "experiments/experiment_log.csv",
            "a", newline=""
        ) as f:

            csv.writer(f).writerow([
                run_id,
                date.today(),
                "Donia",
                "frequency_study",
                "frequency",
                f"{method}_{mode}",
                json.dumps(params),
                42,
                elapsed,
                mean_iou
            ])

        print(
            f"{method:12s} | "
            f"{mode:9s} | "
            f"D0: {cutoff:3d} | "
            f"IoU: {mean_iou:.4f} | "
            f"STD: {std_iou:.4f} | "
            f"Dice: {mean_dice:.4f}",
            flush=True
        )

    results.sort(
        key=lambda r: r[4],
        reverse=True
    )

    with open(
        "experiments/frequency_comparison.csv",
        "w", newline=""
    ) as f:

        writer = csv.writer(f)

        writer.writerow([
            "run_id",
            "method",
            "mode",
            "cutoff",
            "mean_iou",
            "std_iou",
            "mean_dice",
            "mean_time_sec",
            "n_images"
        ])

        writer.writerows(results)

    print("\nBEST FREQUENCY CONFIGURATION:")
    print("Method:", results[0][1])
    print("Mode:", results[0][2])
    print("Cutoff:", results[0][3])
    print("Mean IoU:", results[0][4])

    print("\nExperiment completed successfully.")


if __name__ == "__main__":
    main()
