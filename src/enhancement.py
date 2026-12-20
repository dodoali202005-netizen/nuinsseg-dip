"""Spatial enhancement; reflect-101 borders for neighbourhood filters."""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def negative(x):
    """Invert intensity values of an 8-bit grayscale image.

    Args:
        x: Input uint8 image array with intensities in ``[0, 255]``.

    Returns:
        Array of the same shape and dtype as ``x`` containing ``255 - x``.
    """
    return 255 - x


def gamma(x, power=0.7):
    """Apply normalized power-law (gamma) intensity transformation.

    Normalizes pixel values to ``[0, 1]``, raises them to ``power``, rescales
    to ``[0, 255]``, and rounds to ``uint8``.

    Args:
        x: Input grayscale image array with values in ``[0, 255]``.
        power: Positive gamma exponent controlling brightness mapping.

    Returns:
        uint8 image array of the same shape as ``x`` with values in ``[0, 255]``.
    """
    return np.rint(255 * (x.astype(float) / 255) ** power).astype(np.uint8)


def stretch(x):
    """Linearly stretch image intensities to span the full ``[0, 255]`` range.

    Returns a copy unchanged when the image is constant (``min == max``).

    Args:
        x: Input grayscale image array.

    Returns:
        uint8 array if non-constant, or a copy of ``x`` if constant.
    """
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

