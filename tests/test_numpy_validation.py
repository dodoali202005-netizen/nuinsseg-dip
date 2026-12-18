
import cv2
import numpy as np
import pytest

from scipy import ndimage as ndi
from scipy import fft

from src.enhancement import (
    negative,
    gamma,
    stretch,
    equalize,
    correlate
)

from src.frequency import spectrum, lowpass
from src.restoration import order_filter
from src.segmentation import otsu, sobel
from src.morphology import binary_op


X = np.array([
    [10, 20, 30, 40, 50],
    [20, 30, 40, 50, 60],
    [30, 40, 255, 60, 70],
    [40, 50, 60, 70, 80],
    [50, 60, 70, 80, 90]
], dtype=np.uint8)


# =====================================
# 1. POINT TRANSFORMATIONS
# =====================================

def test_negative():

    actual = negative(X)
    expected = cv2.bitwise_not(X)

    np.testing.assert_array_equal(
        actual, expected
    )

    assert actual[0, 0] == 245
    assert actual[2, 2] == 0


@pytest.mark.parametrize(
    "power", [0.5, 0.7, 2.0]
)
def test_gamma(power):

    lut = np.rint(
        255 * (np.arange(256) / 255.0) ** power
    ).astype(np.uint8)

    expected = cv2.LUT(X, lut)
    actual = gamma(X, power)

    np.testing.assert_array_equal(
        actual, expected
    )

    assert actual[2, 2] == 255


def test_gamma_by_hand():

    image = np.array([
        [0, 64, 255],
        [64, 255, 0],
        [255, 0, 64]
    ], dtype=np.uint8)

    expected = np.array([
        [0, 128, 255],
        [128, 255, 0],
        [255, 0, 128]
    ], dtype=np.uint8)

    np.testing.assert_array_equal(
        gamma(image, 0.5),
        expected
    )


def test_contrast_stretch():

    image = np.array([
        [50, 100, 150],
        [50, 100, 150],
        [50, 100, 150]
    ], dtype=np.uint8)

    expected = cv2.normalize(
        image,
        None,
        0,
        255,
        cv2.NORM_MINMAX
    )

    actual = stretch(image)

    # Allow one gray-level difference caused
    # by platform-dependent rounding.
    np.testing.assert_allclose(
        actual.astype(np.float64),
        expected.astype(np.float64),
        atol=1,
        rtol=0
    )

    assert actual.shape == image.shape
    assert actual.dtype == np.uint8
    assert actual.min() == 0
    assert actual.max() == 255
def test_constant_stretch():

    image = np.full(
        (3, 3), 80, dtype=np.uint8
    )

    np.testing.assert_array_equal(
        stretch(image), image
    )


def test_equalization_extended():

    np.testing.assert_array_equal(
        equalize(X),
        cv2.equalizeHist(X)
    )


# =====================================
# 2. SPATIAL FILTERING
# =====================================

@pytest.mark.parametrize(
    "size", [3, 5, 7]
)
def test_mean_filter(size):

    kernel = np.ones(
        (size, size), dtype=float
    ) / (size * size)

    actual = correlate(X, kernel)

    expected = cv2.filter2D(
        X,
        cv2.CV_64F,
        kernel,
        borderType=cv2.BORDER_REFLECT_101
    )

    np.testing.assert_allclose(
        actual,
        expected,
        atol=1e-10
    )


@pytest.mark.parametrize(
    "size", [3, 5, 7]
)
def test_gaussian_filter(size):

    g = cv2.getGaussianKernel(
        size, 0
    )

    kernel = g @ g.T

    actual = correlate(X, kernel)

    expected = cv2.GaussianBlur(
        X.astype(np.float64),
        (size, size),
        sigmaX=0,
        borderType=cv2.BORDER_REFLECT_101
    )

    np.testing.assert_allclose(
        actual,
        expected,
        atol=1e-10
    )


def test_laplacian():

    kernel = np.array([
        [0, 1, 0],
        [1, -4, 1],
        [0, 1, 0]
    ], dtype=float)

    actual = correlate(X, kernel)

    expected = cv2.Laplacian(
        X,
        cv2.CV_64F,
        ksize=1,
        borderType=cv2.BORDER_REFLECT_101
    )

    np.testing.assert_allclose(
        actual,
        expected,
        atol=1e-10
    )

    assert actual[2, 2] == -820


# =====================================
# 3. FREQUENCY DOMAIN
# =====================================

def test_spectrum():

    actual = spectrum(X)

    expected = np.log1p(
        np.abs(
            fft.fftshift(
                fft.fft2(
                    X.astype(float)
                )
            )
        )
    )

    np.testing.assert_allclose(
        actual,
        expected,
        atol=1e-10
    )

    assert actual[2, 2] == pytest.approx(
        np.log1p(X.sum())
    )


def reference_lowpass(
    image,
    cutoff,
    method,
    order=2
):

    rows, cols = image.shape

    u = fft.fftshift(
        fft.fftfreq(rows)
    ) * rows

    v = fft.fftshift(
        fft.fftfreq(cols)
    ) * cols

    U, V = np.meshgrid(
        u, v, indexing="ij"
    )

    distance = np.hypot(U, V)

    if method == "ideal":

        H = distance <= cutoff

    elif method == "butterworth":

        H = 1 / (
            1 + (distance / cutoff)
            ** (2 * order)
        )

    elif method == "gaussian":

        H = np.exp(
            -(distance ** 2)
            / (2 * cutoff ** 2)
        )

    else:
        raise ValueError(method)

    F = fft.fftshift(
        fft.fft2(
            image.astype(float)
        )
    )

    result = fft.ifft2(
        fft.ifftshift(F * H)
    ).real

    return np.clip(
        np.rint(result), 0, 255
    ).astype(np.uint8)


@pytest.mark.parametrize(
    "method",
    ["ideal", "butterworth", "gaussian"]
)
@pytest.mark.parametrize(
    "cutoff", [1, 2, 3]
)
def test_frequency_lowpass(
    method, cutoff
):

    actual = lowpass(
        X,
        cutoff=cutoff,
        method=method
    )

    expected = reference_lowpass(
        X,
        cutoff,
        method
    )

    np.testing.assert_allclose(
        actual.astype(float),
        expected.astype(float),
        atol=1,
        rtol=0
    )


@pytest.mark.parametrize(
    "method",
    ["ideal", "butterworth", "gaussian"]
)
def test_frequency_constant_image(method):

    image = np.full(
        (5, 5), 100, dtype=np.uint8
    )

    actual = lowpass(
        image,
        cutoff=2,
        method=method
    )

    np.testing.assert_array_equal(
        actual, image
    )


def test_ideal_lowpass_dc_only():

    image = np.array([
        [0, 10, 20],
        [30, 40, 50],
        [60, 70, 80]
    ], dtype=np.uint8)

    actual = lowpass(
        image,
        cutoff=0.5,
        method="ideal"
    )

    expected = np.full(
        (3, 3), 40, dtype=np.uint8
    )

    np.testing.assert_array_equal(
        actual, expected
    )


# =====================================
# 4. IMAGE RESTORATION
# =====================================

@pytest.mark.parametrize(
    "size", [3, 5, 7]
)
def test_median_filter(size):

    actual = order_filter(
        X, size, "median"
    )

    expected = ndi.median_filter(
        X,
        size=size,
        mode="mirror"
    )

    np.testing.assert_array_equal(
        actual, expected
    )


@pytest.mark.parametrize(
    "size", [3, 5, 7]
)
def test_min_filter(size):

    actual = order_filter(
        X, size, "min"
    )

    expected = ndi.minimum_filter(
        X,
        size=size,
        mode="mirror"
    )

    np.testing.assert_array_equal(
        actual, expected
    )


@pytest.mark.parametrize(
    "size", [3, 5, 7]
)
def test_max_filter(size):

    actual = order_filter(
        X, size, "max"
    )

    expected = ndi.maximum_filter(
        X,
        size=size,
        mode="mirror"
    )

    np.testing.assert_array_equal(
        actual, expected
    )


def test_midpoint_filter():

    actual = order_filter(
        X, 3, "midpoint"
    )

    minimum = ndi.minimum_filter(
        X, size=3, mode="mirror"
    ).astype(float)

    maximum = ndi.maximum_filter(
        X, size=3, mode="mirror"
    ).astype(float)

    expected = np.rint(
        (minimum + maximum) / 2
    ).astype(np.uint8)

    np.testing.assert_array_equal(
        actual, expected
    )

    assert actual[2, 2] == 142


def test_alpha_trimmed_filter():

    actual = order_filter(
        X, 3, "alpha_trimmed"
    )

    def trimmed_mean(values):

        values = np.sort(values)

        return values[1:-1].mean()

    expected = ndi.generic_filter(
        X.astype(float),
        trimmed_mean,
        size=3,
        mode="mirror"
    )

    expected = np.rint(
        expected
    ).astype(np.uint8)

    np.testing.assert_array_equal(
        actual, expected
    )

    assert actual[2, 2] == 53


# =====================================
# 5. SEGMENTATION AND EDGE DETECTION
# =====================================

def test_otsu_extended():

    actual = otsu(X)

    expected, _ = cv2.threshold(
        X,
        0,
        255,
        cv2.THRESH_BINARY_INV
        + cv2.THRESH_OTSU
    )

    assert actual == expected


def test_otsu_by_hand():

    image = np.array([
        [0, 0, 0],
        [0, 200, 200],
        [200, 200, 200]
    ], dtype=np.uint8)

    threshold = otsu(image)

    assert threshold == 0

    actual = image <= threshold

    expected = np.array([
        [1, 1, 1],
        [1, 0, 0],
        [0, 0, 0]
    ], dtype=bool)

    np.testing.assert_array_equal(
        actual, expected
    )


def test_sobel_extended():

    actual = sobel(X)

    gx = cv2.Sobel(
        X,
        cv2.CV_64F,
        1, 0,
        ksize=3,
        borderType=cv2.BORDER_REFLECT_101
    )

    gy = cv2.Sobel(
        X,
        cv2.CV_64F,
        0, 1,
        ksize=3,
        borderType=cv2.BORDER_REFLECT_101
    )

    expected = np.hypot(gx, gy)

    np.testing.assert_allclose(
        actual,
        expected,
        atol=1e-10
    )


def test_sobel_constant_image():

    image = np.full(
        (5, 5), 100, dtype=np.uint8
    )

    assert np.all(sobel(image) == 0)


# =====================================
# 6. BINARY MORPHOLOGY
# =====================================

MASK = np.array([
    [0, 0, 0, 0, 1],
    [0, 1, 1, 1, 0],
    [0, 1, 1, 1, 0],
    [0, 1, 1, 1, 0],
    [0, 0, 0, 0, 0]
], dtype=np.uint8)


@pytest.mark.parametrize(
    "size", [3, 5, 7]
)
@pytest.mark.parametrize(
    "shape",
    [cv2.MORPH_RECT, cv2.MORPH_ELLIPSE]
)
@pytest.mark.parametrize(
    "operation", ["erosion", "dilation"]
)
def test_binary_morphology(
    size, shape, operation
):

    kernel = cv2.getStructuringElement(
        shape, (size, size)
    )

    actual = binary_op(
        MASK,
        kernel,
        operation
    )

    function = (
        cv2.erode
        if operation == "erosion"
        else cv2.dilate
    )

    expected = function(
        MASK,
        kernel,
        borderType=cv2.BORDER_CONSTANT,
        borderValue=0
    )

    np.testing.assert_array_equal(
        actual,
        expected > 0
    )


def test_opening():

    kernel = np.ones(
        (3, 3), dtype=np.uint8
    )

    eroded = binary_op(
        MASK, kernel, "erosion"
    )

    actual = binary_op(
        eroded, kernel, "dilation"
    )

    expected = cv2.morphologyEx(
        MASK,
        cv2.MORPH_OPEN,
        kernel,
        borderType=cv2.BORDER_CONSTANT,
        borderValue=0
    )

    np.testing.assert_array_equal(
        actual,
        expected > 0
    )

    assert actual.sum() == 9


def test_closing():

    kernel = np.ones(
        (3, 3), dtype=np.uint8
    )

    dilated = binary_op(
        MASK, kernel, "dilation"
    )

    actual = binary_op(
        dilated, kernel, "erosion"
    )

    expected = cv2.morphologyEx(
        MASK,
        cv2.MORPH_CLOSE,
        kernel,
        borderType=cv2.BORDER_CONSTANT,
        borderValue=0
    )

    np.testing.assert_array_equal(
        actual,
        expected > 0
    )


def test_erosion_by_hand():

    kernel = np.ones(
        (3, 3), dtype=np.uint8
    )

    actual = binary_op(
        MASK, kernel, "erosion"
    )

    expected = np.zeros(
        (5, 5), dtype=bool
    )

    expected[2, 2] = True

    np.testing.assert_array_equal(
        actual, expected
    )


# =====================================
# 7. INVALID PARAMETERS
# =====================================

@pytest.mark.parametrize(
    "size", [0, 2, 4, -1]
)
def test_invalid_filter_size(size):

    with pytest.raises(ValueError):

        order_filter(
            X, size, "median"
        )


@pytest.mark.parametrize(
    "cutoff", [0, -1]
)
def test_invalid_frequency_cutoff(cutoff):

    with pytest.raises(ValueError):

        lowpass(
            X, cutoff=cutoff
        )
