import cv2
import numpy as np
import pytest

from src.enhancement import correlate
from src.frequency import frequency_correlate


rng = np.random.default_rng(42)

IMAGE = rng.integers(
    0, 256, (32, 32), dtype=np.uint8
)


@pytest.mark.parametrize("size", [3, 5, 7])
def test_mean_filter(size):

    kernel = np.ones((size, size)) / size**2

    spatial = correlate(IMAGE, kernel)
    frequency = frequency_correlate(IMAGE, kernel)

    np.testing.assert_allclose(
        spatial, frequency, atol=1e-9, rtol=0
    )


@pytest.mark.parametrize("size", [3, 5, 7])
def test_gaussian_filter(size):

    g = cv2.getGaussianKernel(size, 0)
    kernel = g @ g.T

    spatial = correlate(IMAGE, kernel)
    frequency = frequency_correlate(IMAGE, kernel)

    np.testing.assert_allclose(
        spatial, frequency, atol=1e-9, rtol=0
    )


def test_laplacian_filter():

    kernel = np.array([
        [0, 1, 0],
        [1, -4, 1],
        [0, 1, 0]
    ], dtype=float)

    np.testing.assert_allclose(
        correlate(IMAGE, kernel),
        frequency_correlate(IMAGE, kernel),
        atol=1e-9,
        rtol=0
    )


def test_sobel_filter():

    kernel = np.array([
        [-1, 0, 1],
        [-2, 0, 2],
        [-1, 0, 1]
    ], dtype=float)

    np.testing.assert_allclose(
        correlate(IMAGE, kernel),
        frequency_correlate(IMAGE, kernel),
        atol=1e-9,
        rtol=0
    )


def test_identity_kernel():

    kernel = np.array([
        [0, 0, 0],
        [0, 1, 0],
        [0, 0, 0]
    ], dtype=float)

    np.testing.assert_allclose(
        frequency_correlate(IMAGE, kernel),
        IMAGE,
        atol=1e-9,
        rtol=0
    )


def test_constant_image():

    image = np.full((10, 10), 100, dtype=np.uint8)
    kernel = np.ones((3, 3)) / 9

    np.testing.assert_allclose(
        frequency_correlate(image, kernel),
        image,
        atol=1e-9,
        rtol=0
    )


def test_hand_worked_example():

    image = np.arange(25).reshape(5, 5)
    kernel = np.ones((3, 3)) / 9

    result = frequency_correlate(image, kernel)

    assert result[0, 0] == pytest.approx(4)
    assert result[2, 2] == pytest.approx(12)
    assert result[4, 4] == pytest.approx(20)


@pytest.mark.parametrize("size", [2, 4, 6])
def test_invalid_kernel(size):

    with pytest.raises(ValueError):
        frequency_correlate(
            IMAGE,
            np.ones((size, size))
        )