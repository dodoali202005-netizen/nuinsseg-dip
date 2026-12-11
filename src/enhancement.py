"""Spatial enhancement; reflect-101 borders for neighbourhood filters."""
import cv2
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def negative(x):
    return 255 - x


def gamma(x, power=0.7):
    return np.rint(255 * (x.astype(float) / 255) ** power).astype(np.uint8)


def stretch(x):
    lo, hi = int(x.min()), int(x.max())
    return x.copy() if lo == hi else np.rint((x.astype(float)-lo)*255/(hi-lo)).astype(np.uint8)


def equalize(x):
    """Histogram equalization using a cumulative histogram."""
    c = np.bincount(x.ravel(), minlength=256).cumsum()
    first = c[np.flatnonzero(c)[0]]
    if first == x.size:
        return x.copy()
    return np.clip(np.rint((c-first)*255/(x.size-first)), 0, 255).astype(np.uint8)[x]


def correlate(x, kernel):
    """NumPy correlation, float64 output, reflect-101 padding."""
    h, w = kernel.shape
    padded = np.pad(x.astype(float), ((h//2,h//2),(w//2,w//2)), mode='reflect')
    return np.einsum('ijkl,kl->ij', sliding_window_view(padded, (h,w)), kernel)
