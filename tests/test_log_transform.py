import cv2
import numpy as np
import pytest

from src.run_stage_comparisons import log_transform


def test_hand_worked_example():

    image = np.array([
        [0, 1, 3],
        [7, 15, 31],
        [63, 127, 255]
    ], dtype=np.uint8)

    expected = np.array([
        [0, 32, 64],
        [96, 128, 159],
        [191, 223, 255]
    ], dtype=np.uint8)

    np.testing.assert_array_equal(
        log_transform(image),
        expected
    )


def test_opencv_reference():

    image = np.arange(
        256, dtype=np.uint8
    ).reshape(16, 16)

    reference = cv2.log(
        image.astype(np.float64) + 1
    )

    reference = np.rint(
        reference * 255 / np.log(256)
    ).astype(np.uint8)

    np.testing.assert_array_equal(
        log_transform(image),
        reference
    )


@pytest.mark.parametrize("value", [0, 255])
def test_boundary_values(value):

    image = np.full(
        (5, 5), value, dtype=np.uint8
    )

    np.testing.assert_array_equal(
        log_transform(image),
        image
    )


def test_monotonicity():

    image = np.arange(
        256, dtype=np.uint8
    ).reshape(16, 16)

    result = log_transform(image)

    assert np.all(
        np.diff(
            result.flatten().astype(int)
        ) >= 0
    )


def test_shape_and_dtype():

    image = np.random.default_rng(42).integers(
        0, 256, (32, 32),
        dtype=np.uint8
    )

    result = log_transform(image)

    assert result.shape == image.shape
    assert result.dtype == np.uint8
