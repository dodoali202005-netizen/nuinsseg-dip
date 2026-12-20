"""Binary morphology with explicit zero padding and component measurements."""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy import ndimage as ndi


def binary_op(mask, kernel, operation):
    """Apply binary morphological erosion or dilation with zero padding.

    Pads the boolean input with ``False`` (0) by ``(h//2, w//2)`` on each axis
    and evaluates sliding windows over the active ``kernel`` elements.

    Args:
        mask: 2D binary/boolean foreground array.
        kernel: 2D structuring element converted to boolean.
        operation: Either ``'erosion'`` or ``'dilation'``.

    Returns:
        2D boolean mask with the same shape as ``mask``.

    Raises:
        ValueError: If ``operation`` is neither ``'erosion'`` nor ``'dilation'``.
    """
    k = np.asarray(kernel, bool)
    h,w = k.shape
    windows = sliding_window_view(np.pad(mask.astype(bool), ((h//2,h//2),(w//2,w//2))), (h,w))
    values = windows[...,k]
    if operation == 'erosion':
        return values.all(axis=-1)
    if operation == 'dilation':
        return values.any(axis=-1)
    raise ValueError(operation)


def measure(mask):
    """Label 8-connected foreground components and measure area and bounding boxes.

    Args:
        mask: 2D binary/boolean foreground mask.

    Returns:
        Dict with ``'count'`` (int), ``'area'`` (total foreground pixels, int),
        and ``'objects'`` (list of dicts with ``'label'``, ``'area'``, and
        ``'bbox'`` as ``[x_min, y_min, x_max_exclusive, y_max_exclusive]``).
    """
    labels, n = ndi.label(mask, structure=np.ones((3,3)))
    objects = []
    for i, sl in enumerate(ndi.find_objects(labels), 1):
        if sl is not None:
            y,x = sl
            objects.append({'label':i,'area':int((labels[sl]==i).sum()),
                            'bbox':[x.start,y.start,x.stop,y.stop]})
    return {'count':n,'area':int(mask.sum()),'objects':objects}

def binary_closing(mask, kernel):
    """NumPy closing: dilation followed by erosion."""

    dilated = binary_op(
        mask,
        kernel,
        "dilation"
    )

    return binary_op(
        dilated,
        kernel,
        "erosion"
    )


def connect_broken_objects(mask, size=3, shape="square"):
    """Connect nearby fragments using morphological closing."""

    if size < 1 or size % 2 == 0:
        raise ValueError("Size must be positive and odd")

    if shape == "square":

        kernel = np.ones(
            (size, size),
            dtype=bool
        )

    elif shape == "ellipse":

        if size == 1:
            kernel = np.ones((1, 1), dtype=bool)
        else:
            radius = size // 2

            y, x = np.ogrid[
                -radius:radius+1,
                -radius:radius+1
            ]

            kernel = (
                x**2 + y**2 <= radius**2
            )

    else:
        raise ValueError(shape)

    return binary_closing(
        np.asarray(mask, dtype=bool),
        kernel
    )