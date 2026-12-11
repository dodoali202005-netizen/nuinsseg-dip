"""Order-statistic restoration with reflect-101 padding."""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def order_filter(x, k=3, method='median'):
    """Return a uint8 filtered image; odd square window."""
    if k < 1 or k % 2 == 0:
        raise ValueError('k must be positive and odd')
    w = sliding_window_view(np.pad(x, k//2, mode='reflect'), (k,k))
    if method == 'median':
        y = np.median(w, axis=(-2,-1))
    elif method == 'min':
        y = w.min(axis=(-2,-1))
    elif method == 'max':
        y = w.max(axis=(-2,-1))
    elif method == 'midpoint':
        y = (w.min(axis=(-2,-1)).astype(float)+w.max(axis=(-2,-1)))/2
    elif method == 'alpha_trimmed':
        if k < 3:
            raise ValueError('alpha trimmed requires k >= 3')
        y = np.sort(w.reshape(*x.shape,k*k), axis=-1)[...,1:-1].mean(axis=-1)
    else:
        raise ValueError(method)
    return np.rint(y).astype(np.uint8)
