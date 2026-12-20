"""Dark-foreground thresholding, edge/point/line responses, and edge linking."""
import numpy as np
from src.enhancement import correlate


def otsu(x):
    """Return threshold maximizing between-class variance."""
    p = np.bincount(x.ravel(), minlength=256).astype(float)
    w = p.cumsum()
    s = (p*np.arange(256)).cumsum()
    den = w*(w[-1]-w)
    score = np.divide((s[-1]*w-s*w[-1])**2, den, out=np.zeros(256), where=den>0)
    return int(np.argmax(score))


def sobel(x):
    """Compute 3x3 Sobel gradient magnitude using reflect-101 correlation.

    Args:
        x: 2D grayscale image array.

    Returns:
        2D float64 gradient magnitude array of the same shape as ``x``.
    """
    k = np.array([[-1,0,1],[-2,0,2],[-1,0,1]])
    return np.hypot(correlate(x,k),correlate(x,k.T))

def point_response(x):
    """Detect isolated intensity changes."""

    kernel = np.array([
        [-1, -1, -1],
        [-1,  8, -1],
        [-1, -1, -1]
    ], dtype=float)

    return np.abs(correlate(x, kernel))


def line_response(x, direction="horizontal"):
    """Directional line detection using NumPy correlation."""

    kernels = {
        "horizontal": [
            [-1, -1, -1],
            [ 2,  2,  2],
            [-1, -1, -1]
        ],

        "vertical": [
            [-1, 2, -1],
            [-1, 2, -1],
            [-1, 2, -1]
        ],

        "diagonal_45": [
            [-1, -1,  2],
            [-1,  2, -1],
            [ 2, -1, -1]
        ],

        "diagonal_135": [
            [ 2, -1, -1],
            [-1,  2, -1],
            [-1, -1,  2]
        ]
    }

    if direction not in kernels:
        raise ValueError(direction)

    kernel = np.array(
        kernels[direction],
        dtype=float
    )

    return np.abs(correlate(x, kernel))

def link_edges(edges, size=3, shape="square"):
    """Link small gaps between detected edge fragments."""

    from src.morphology import connect_broken_objects

    return connect_broken_objects(
        edges,
        size=size,
        shape=shape
    )