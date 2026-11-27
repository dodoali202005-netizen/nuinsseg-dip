"""Metrics used everywhere in the project (written once, tested by hand)."""
import numpy as np


def mse(a, b):
    """Mean squared error between two arrays of the same shape."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch: {a.shape} vs {b.shape}")
    return float(np.mean((a - b) ** 2))


def psnr(a, b, peak=255.0):
    """PSNR = 10 log10(peak^2 / MSE); returns inf for identical images."""
    m = mse(a, b)
    return float("inf") if m == 0 else float(10 * np.log10(peak ** 2 / m))


def iou(pred, gt):
    """Intersection over union of two binary masks: |A and B| / |A or B|.

    Two empty masks give 1.0 (a perfect 'nothing there' answer).
    """
    p = np.asarray(pred).astype(bool)
    g = np.asarray(gt).astype(bool)
    union = np.logical_or(p, g).sum()
    if union == 0:
        return 1.0
    return float(np.logical_and(p, g).sum() / union)


def dice(pred, gt):
    """Dice coefficient (reported as a secondary metric only)."""
    p = np.asarray(pred).astype(bool)
    g = np.asarray(gt).astype(bool)
    s = p.sum() + g.sum()
    return 1.0 if s == 0 else float(2 * np.logical_and(p, g).sum() / s)
