"""Centralized metrics used throughout the project."""

import numpy as np


def mse(a, b):
    """Mean squared error."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)

    if a.shape != b.shape:
        raise ValueError(f"shape mismatch: {a.shape} vs {b.shape}")

    return float(np.mean((a - b) ** 2))


def psnr_from_mse(m, peak=255.0):
    """Calculate PSNR from an existing MSE value."""
    if m == 0:
        return float("inf")

    return float(10 * np.log10(peak ** 2 / m))


def psnr(a, b, peak=255.0):
    """Calculate PSNR between two images."""
    return psnr_from_mse(mse(a, b), peak)


def iou(pred, gt):
    """Intersection over Union."""
    p = np.asarray(pred).astype(bool)
    g = np.asarray(gt).astype(bool)

    if p.shape != g.shape:
        raise ValueError("mask shape mismatch")

    union = np.logical_or(p, g).sum()

    if union == 0:
        return 1.0

    return float(np.logical_and(p, g).sum() / union)


def dice(pred, gt):
    """Dice coefficient."""
    p = np.asarray(pred).astype(bool)
    g = np.asarray(gt).astype(bool)

    if p.shape != g.shape:
        raise ValueError("mask shape mismatch")

    s = p.sum() + g.sum()

    return 1.0 if s == 0 else float(
        2 * np.logical_and(p, g).sum() / s
    )

def instance_count(labels):
    """Count unique non-zero instance IDs."""

    labels = np.asarray(labels)

    if labels.ndim != 2:
        raise ValueError("Expected a 2D label mask")

    if not np.issubdtype(labels.dtype, np.integer):
        raise ValueError("Expected integer labels")

    if np.any(labels < 0):
        raise ValueError("Negative instance labels")

    return int(np.count_nonzero(np.unique(labels)))


def count_error(pred_count, true_count):
    """Absolute difference between predicted and true counts."""

    if pred_count < 0 or true_count < 0:
        raise ValueError("Counts cannot be negative")

    return abs(int(pred_count) - int(true_count))