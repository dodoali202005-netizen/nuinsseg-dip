"""Centered Fourier spectrum and radial low-pass filters."""
import numpy as np


def spectrum(x):
    """Compute the log-scaled centered 2D Fourier magnitude spectrum.

    Applies ``log(1 + |fftshift(fft2(x))|)`` with periodic DFT boundaries.

    Args:
        x: 2D grayscale image array (integer or floating-point).

    Returns:
        2D float64 array of the same shape containing non-negative log magnitudes.
    """
    return np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(x))))


def lowpass(x, cutoff=30, method='gaussian', order=2):
    """Apply a centered radial frequency-domain low-pass filter.

    Uses an unpadded 2D DFT (periodic wraparound boundary assumption).

    Args:
        x: 2D grayscale image array with intensities in ``[0, 255]``.
        cutoff: Positive radial cutoff frequency ``D0`` in DFT bins.
        method: Filter type: ``'gaussian'``, ``'butterworth'``, or ``'ideal'``.
        order: Positive filter order used by ``'butterworth'``.

    Returns:
        2D uint8 filtered image clipped and rounded to ``[0, 255]``.

    Raises:
        ValueError: If ``cutoff`` or ``order`` is non-positive, or ``method`` is
            unknown.
    """
    if cutoff <= 0 or order <= 0:
        raise ValueError('positive cutoff and order required')
    h,w = x.shape
    d2 = (np.arange(h)-h//2)[:,None]**2 + (np.arange(w)-w//2)[None,:]**2
    if method == 'gaussian':
        mask = np.exp(-d2/(2*cutoff**2))
    elif method == 'butterworth':
        mask = 1/(1+(d2/cutoff**2)**order)
    elif method == 'ideal':
        mask = d2 <= cutoff**2
    else:
        raise ValueError(method)
    f = np.fft.fftshift(np.fft.fft2(x))
    return np.clip(np.rint(np.fft.ifft2(np.fft.ifftshift(f*mask)).real),0,255).astype(np.uint8)

def frequency_correlate(x, kernel):
    """Frequency-domain correlation with reflect-101 padding."""

    x = np.asarray(x, dtype=np.float64)
    kernel = np.asarray(kernel, dtype=np.float64)

    if x.ndim != 2 or kernel.ndim != 2:
        raise ValueError("Expected 2D image and kernel")

    kh, kw = kernel.shape

    if kh == 0 or kw == 0 or kh % 2 == 0 or kw % 2 == 0:
        raise ValueError("Kernel dimensions must be positive and odd")

    # Same padding as spatial correlation
    padded = np.pad(
        x,
        ((kh // 2, kh // 2), (kw // 2, kw // 2)),
        mode="reflect"
    )

    # Flip kernel to implement correlation via convolution
    flipped = kernel[::-1, ::-1]

    # FFT dimensions for linear convolution
    fft_shape = (
        padded.shape[0] + kh - 1,
        padded.shape[1] + kw - 1
    )

    # Transform image and kernel
    F = np.fft.fft2(padded, s=fft_shape)
    H = np.fft.fft2(flipped, s=fft_shape)

    # Frequency-domain multiplication
    result = np.fft.ifft2(F * H).real

    # Extract valid region
    h, w = x.shape

    return result[
        kh - 1:kh - 1 + h,
        kw - 1:kw - 1 + w
    ]