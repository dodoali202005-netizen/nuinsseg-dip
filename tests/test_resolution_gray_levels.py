import cv2
import numpy as np
import pytest

from src.data import (
    reduce_spatial_resolution,
    reduce_gray_levels
)


IMAGE = np.tile(
    np.arange(256, dtype=np.uint8),
    (256, 1)
)


@pytest.mark.parametrize("size", [128, 64, 32])
def test_spatial_shape_and_dtype(size):

    result = reduce_spatial_resolution(
        IMAGE, size
    )

    assert result.shape == IMAGE.shape
    assert result.dtype == np.uint8


def test_spatial_identity():

    result = reduce_spatial_resolution(
        IMAGE, 256
    )

    np.testing.assert_array_equal(
        result, IMAGE
    )


def test_spatial_against_opencv():

    reduced = cv2.resize(
        IMAGE,
        (64, 64),
        interpolation=cv2.INTER_AREA
    )

    expected = cv2.resize(
        reduced,
        (256, 256),
        interpolation=cv2.INTER_LINEAR
    )

    actual = reduce_spatial_resolution(
        IMAGE, 64
    )

    np.testing.assert_array_equal(
        actual, expected
    )


def test_spatial_constant_image():

    image = np.full(
        (64, 64), 120, dtype=np.uint8
    )

    result = reduce_spatial_resolution(
        image, 16
    )

    np.testing.assert_array_equal(
        result, image
    )


def test_spatial_hand_example():

    image = np.array([
        [0, 100],
        [100, 200]
    ], dtype=np.uint8)

    result = reduce_spatial_resolution(
        image, 1
    )

    expected = np.full(
        (2, 2), 100, dtype=np.uint8
    )

    np.testing.assert_array_equal(
        result, expected
    )


@pytest.mark.parametrize("size", [0, -1, 257])
def test_invalid_spatial_size(size):

    with pytest.raises(ValueError):
        reduce_spatial_resolution(
            IMAGE, size
        )


@pytest.mark.parametrize(
    "levels", [256, 64, 16, 4, 2]
)
def test_gray_level_count(levels):

    result = reduce_gray_levels(
        IMAGE, levels
    )

    assert len(np.unique(result)) == levels
    assert result.shape == IMAGE.shape
    assert result.dtype == np.uint8


def test_gray_identity():

    np.testing.assert_array_equal(
        reduce_gray_levels(IMAGE, 256),
        IMAGE
    )


def test_four_gray_levels():

    result = reduce_gray_levels(
        IMAGE, 4
    )

    np.testing.assert_array_equal(
        np.unique(result),
        [0, 85, 170, 255]
    )


def test_gray_hand_example():

    image = np.array([
        [0, 40, 50],
        [100, 130, 170],
        [200, 220, 255]
    ], dtype=np.uint8)

    expected = np.array([
        [0, 0, 85],
        [85, 170, 170],
        [170, 255, 255]
    ], dtype=np.uint8)

    np.testing.assert_array_equal(
        reduce_gray_levels(image, 4),
        expected
    )


def test_binary_gray_levels():

    result = reduce_gray_levels(
        IMAGE, 2
    )

    np.testing.assert_array_equal(
        np.unique(result),
        [0, 255]
    )


@pytest.mark.parametrize(
    "levels", [0, 1, 257, 4.5]
)
def test_invalid_gray_levels(levels):

    with pytest.raises(ValueError):
        reduce_gray_levels(
            IMAGE, levels
        )


@pytest.mark.parametrize("function,parameter", [
    (reduce_spatial_resolution, 16),
    (reduce_gray_levels, 4)
])
def test_invalid_color_image(function, parameter):

    image = np.zeros(
        (32, 32, 3), dtype=np.uint8
    )

    with pytest.raises(ValueError):
        function(image, parameter)


@pytest.mark.parametrize("function,parameter", [
    (reduce_spatial_resolution, 16),
    (reduce_gray_levels, 4)
])
def test_invalid_dtype(function, parameter):

    image = np.zeros(
        (32, 32), dtype=np.float32
    )

    with pytest.raises(ValueError):
        function(image, parameter)