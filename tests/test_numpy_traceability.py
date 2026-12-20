"""Executable checks matching docs/hand_worked_examples.md and library references."""
import cv2
import numpy as np
import pytest
from scipy import fft, ndimage as ndi

from src.data import reduce_gray_levels
from src.enhancement import correlate, equalize, negative, stretch
from src.frequency import frequency_correlate, lowpass, spectrum
from src.metrics import count_error, dice, instance_count, iou, mse, psnr_from_mse
from src.morphology import binary_closing, binary_op, measure
from src.restoration import order_filter


def test_negative_hand_example():
    """Verify negative transform on the §2 hand-worked 3x3 matrix vs. OpenCV."""
    image = np.array([[0, 50, 100], [120, 150, 200], [220, 240, 255]], dtype=np.uint8)
    expected = np.array([[255, 205, 155], [135, 105, 55], [35, 15, 0]], dtype=np.uint8)
    actual = negative(image)
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(actual, cv2.bitwise_not(image))


def test_stretch_hand_example():
    """Verify contrast stretching on the §4 hand-worked 3x3 matrix."""
    image = np.array([[50, 100, 150]] * 3, dtype=np.uint8)
    expected = np.array([[0, 128, 255]] * 3, dtype=np.uint8)
    np.testing.assert_array_equal(stretch(image), expected)


def test_equalize_hand_example():
    """Verify histogram equalization on the §5 hand-worked 3x3 matrix vs. OpenCV."""
    image = np.array([[0, 0, 10], [0, 10, 10], [20, 20, 20]], dtype=np.uint8)
    expected = np.array([[0, 0, 128], [0, 128, 128], [255, 255, 255]], dtype=np.uint8)
    actual = equalize(image)
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(actual, cv2.equalizeHist(image))


def test_gaussian_3x3_hand_example():
    """Verify §8 Gaussian center calculation (101.25) vs. cv2.filter2D reflect-101."""
    image = np.array([[30, 40, 50], [40, 255, 60], [50, 60, 70]], dtype=np.uint8)
    kernel = np.array([[1, 2, 1], [2, 4, 2], [1, 2, 1]], dtype=np.float64) / 16.0
    actual = correlate(image, kernel)
    ref = cv2.filter2D(image, cv2.CV_64F, kernel, borderType=cv2.BORDER_REFLECT_101)
    assert actual[1, 1] == pytest.approx(101.25)
    np.testing.assert_allclose(actual, ref, atol=1e-10)


def test_laplacian_3x3_hand_example():
    """Verify §9 Laplacian center calculation (-820) vs. cv2.Laplacian reflect-101."""
    image = np.array([[30, 40, 50], [40, 255, 60], [50, 60, 70]], dtype=np.uint8)
    kernel = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=np.float64)
    actual = correlate(image, kernel)
    ref = cv2.Laplacian(image, cv2.CV_64F, ksize=1, borderType=cv2.BORDER_REFLECT_101)
    assert actual[1, 1] == pytest.approx(-820.0)
    np.testing.assert_allclose(actual, ref, atol=1e-10)


@pytest.mark.parametrize(
    "method,center_expected",
    [
        ("median", 50),
        ("min", 30),
        ("max", 255),
        ("midpoint", 142),
        ("alpha_trimmed", 53),
    ],
)
def test_order_filters_hand_examples(method, center_expected):
    """Verify §11-§15 center outputs for all five order-statistic filters."""
    image = np.array([[30, 40, 50], [40, 255, 60], [50, 60, 70]], dtype=np.uint8)
    actual = order_filter(image, k=3, method=method)
    assert int(actual[1, 1]) == center_expected
    assert actual.dtype == np.uint8


def test_spectrum_hand_example():
    """Verify §16 centered Fourier log-magnitude DC value vs. scipy.fft."""
    image = np.array([[0, 10, 20], [30, 40, 50], [60, 70, 80]], dtype=np.uint8)
    actual = spectrum(image)
    ref = np.log1p(np.abs(fft.fftshift(fft.fft2(image.astype(float)))))
    assert actual[1, 1] == pytest.approx(np.log1p(360.0))
    np.testing.assert_allclose(actual, ref, atol=1e-10)


def test_lowpass_butterworth_and_gaussian_hand_values():
    """Verify §18-§19 Butterworth/Gaussian 3x3 transfer matrices via scipy.fft."""
    rng = np.random.default_rng(42)
    image = rng.integers(0, 256, (3, 3), dtype=np.uint8)
    f_shift = fft.fftshift(fft.fft2(image.astype(float)))

    h_butter = np.array([[0.2, 0.5, 0.2], [0.5, 1.0, 0.5], [0.2, 0.5, 0.2]])
    exp_butter = np.clip(np.rint(fft.ifft2(fft.ifftshift(f_shift * h_butter)).real), 0, 255)
    np.testing.assert_array_equal(
        lowpass(image, cutoff=1, method="butterworth", order=2),
        exp_butter.astype(np.uint8),
    )

    e1, e2 = np.exp(-0.5), np.exp(-1.0)
    h_gauss = np.array([[e2, e1, e2], [e1, 1.0, e1], [e2, e1, e2]])
    exp_gauss = np.clip(np.rint(fft.ifft2(fft.ifftshift(f_shift * h_gauss)).real), 0, 255)
    np.testing.assert_array_equal(
        lowpass(image, cutoff=1, method="gaussian"),
        exp_gauss.astype(np.uint8),
    )


def test_frequency_correlate_vs_opencv():
    """Compare frequency-domain correlation directly against cv2.filter2D reflect-101."""
    image = np.arange(25, dtype=np.uint8).reshape(5, 5)
    kernel = np.ones((3, 3), dtype=np.float64) / 9.0
    actual = frequency_correlate(image, kernel)
    ref = cv2.filter2D(image, cv2.CV_64F, kernel, borderType=cv2.BORDER_REFLECT_101)
    assert actual[0, 0] == pytest.approx(4.0)
    assert actual[2, 2] == pytest.approx(12.0)
    assert actual[4, 4] == pytest.approx(20.0)
    np.testing.assert_allclose(actual, ref, atol=1e-9, rtol=0)


def test_dilation_and_closing_hand_examples():
    """Verify §22 dilation and §24 closing hole-fill against OpenCV zero-padding."""
    single = np.zeros((5, 5), dtype=np.uint8)
    single[2, 2] = 1
    k = np.ones((3, 3), dtype=np.uint8)
    dilated = binary_op(single, k, "dilation")
    assert dilated.sum() == 9
    np.testing.assert_array_equal(
        dilated, cv2.dilate(single, k, borderType=cv2.BORDER_CONSTANT, borderValue=0) > 0
    )

    ring = np.array([
        [0, 0, 0, 0, 0],
        [0, 1, 1, 1, 0],
        [0, 1, 0, 1, 0],
        [0, 1, 1, 1, 0],
        [0, 0, 0, 0, 0],
    ], dtype=np.uint8)
    closed = binary_closing(ring, k)
    assert closed[2, 2]
    assert closed.sum() == 9
    np.testing.assert_array_equal(
        closed,
        cv2.morphologyEx(ring, cv2.MORPH_CLOSE, k, borderType=cv2.BORDER_CONSTANT, borderValue=0)
        > 0,
    )


def test_measure_matches_opencv_connected_components():
    """Verify 8-connected count, areas, and bounding boxes against OpenCV stats."""
    mask = np.array([
        [1, 1, 0, 0],
        [0, 0, 1, 0],
        [0, 0, 0, 0],
        [1, 0, 0, 1],
    ], dtype=bool)
    result = measure(mask)
    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8), connectivity=8
    )
    assert result["count"] == num_labels - 1 == 3
    assert result["area"] == int(mask.sum()) == 5
    # Verify exact match with OpenCV (x, y, x+w, y+h) and area sets
    actual_objs = sorted((o["area"], tuple(o["bbox"])) for o in result["objects"])
    expected_objs = sorted(
        (
            int(stats[i, cv2.CC_STAT_AREA]),
            (
                int(stats[i, cv2.CC_STAT_LEFT]),
                int(stats[i, cv2.CC_STAT_TOP]),
                int(stats[i, cv2.CC_STAT_LEFT] + stats[i, cv2.CC_STAT_WIDTH]),
                int(stats[i, cv2.CC_STAT_TOP] + stats[i, cv2.CC_STAT_HEIGHT]),
            ),
        )
        for i in range(1, num_labels)
    )
    assert actual_objs == expected_objs
    # Also confirm agreement with scipy.ndimage.label (8-connectivity)
    _, n_ndi = ndi.label(mask, structure=np.ones((3, 3)))
    assert result["count"] == n_ndi


def test_metrics_doc_hand_examples():
    """Verify exact §25-§28 IoU, Dice, MSE, and PSNR arrays from documentation."""
    gt = np.array([[1, 1, 0], [1, 0, 0], [0, 0, 0]])
    pred = np.array([[1, 1, 0], [0, 1, 0], [0, 0, 0]])
    assert iou(pred, gt) == pytest.approx(0.5)
    assert dice(pred, gt) == pytest.approx(4.0 / 6.0)

    orig = np.array([[10, 20, 30], [40, 50, 60], [70, 80, 90]], dtype=np.uint8)
    rest = np.array([[12, 20, 28], [40, 50, 60], [70, 80, 90]], dtype=np.uint8)
    m = mse(orig, rest)
    assert m == pytest.approx(8.0 / 9.0)
    assert psnr_from_mse(m) == pytest.approx(10.0 * np.log10(255.0**2 / (8.0 / 9.0)))


def test_gray_quantization_and_count_doc_examples():
    """Verify §32 gray-level quantization and instance count error doc examples."""
    levels = np.array([[0, 64, 128, 192, 255]], dtype=np.uint8)
    np.testing.assert_array_equal(
        reduce_gray_levels(levels, 4),
        np.array([[0, 85, 170, 170, 255]], dtype=np.uint8),
    )
    labels = np.array([[0, 1, 1], [0, 0, 0], [2, 2, 3]], dtype=np.uint16)
    true_n = instance_count(labels)
    assert true_n == 3
    assert count_error(5, true_n) == 2
