import cv2
import numpy as np
import pytest

from src.morphology import (
    binary_closing,
    connect_broken_objects,
    measure
)

from src.segmentation import link_edges


@pytest.mark.parametrize("size", [3, 5, 7])
@pytest.mark.parametrize("shape", ["square", "ellipse"])
def test_closing_against_opencv(size, shape):

    rng = np.random.default_rng(42)
    mask = rng.random((32, 32)) > 0.7

    if shape == "square":
        kernel = np.ones(
            (size, size), dtype=np.uint8
        )
    else:
        radius = size // 2

        y, x = np.ogrid[
            -radius:radius+1,
            -radius:radius+1
        ]

        kernel = (
            x**2 + y**2 <= radius**2
        ).astype(np.uint8)

    expected = cv2.morphologyEx(
        mask.astype(np.uint8),
        cv2.MORPH_CLOSE,
        kernel,
        borderType=cv2.BORDER_CONSTANT,
        borderValue=0
    ) > 0

    actual = connect_broken_objects(
        mask, size, shape
    )

    np.testing.assert_array_equal(
        actual, expected
    )


def test_connect_small_gap():

    mask = np.zeros((9, 9), dtype=bool)

    mask[4, 2:4] = True
    mask[4, 5:7] = True

    result = link_edges(mask, 3, "square")

    assert measure(mask)["count"] == 2
    assert measure(result)["count"] == 1
    assert result[4, 4]


def test_preserve_distant_objects():

    mask = np.zeros((15, 15), dtype=bool)

    mask[7, 2:4] = True
    mask[7, 11:13] = True

    result = link_edges(mask, 3, "square")

    assert measure(result)["count"] == 2


def test_empty_mask():

    mask = np.zeros((9, 9), dtype=bool)

    result = connect_broken_objects(mask)

    assert not result.any()


def test_identity_kernel():

    rng = np.random.default_rng(42)
    mask = rng.random((9, 9)) > 0.5

    result = binary_closing(
        mask,
        np.ones((1, 1), dtype=bool)
    )

    np.testing.assert_array_equal(
        result, mask
    )


@pytest.mark.parametrize("size", [0, -1, 2, 4])
def test_invalid_size(size):

    mask = np.zeros((9, 9), dtype=bool)

    with pytest.raises(ValueError):
        connect_broken_objects(mask, size)


def test_invalid_shape():

    mask = np.zeros((9, 9), dtype=bool)

    with pytest.raises(ValueError):
        connect_broken_objects(
            mask, 3, "invalid"
        )


def test_edge_linking_consistency():

    mask = np.zeros((9, 9), dtype=bool)

    mask[4, 2:4] = True
    mask[4, 5:7] = True

    np.testing.assert_array_equal(
        link_edges(mask, 3, "square"),
        connect_broken_objects(
            mask, 3, "square"
        )
    )