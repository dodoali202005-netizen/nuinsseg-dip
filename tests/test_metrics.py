"""Metric tests on small arrays worked by hand."""
import numpy as np
import pytest

from src.data import degrade
from src.metrics import dice, iou, mse, psnr


def test_mse_by_hand():
    a = np.array([[0, 2], [4, 6]])
    b = np.array([[1, 2], [2, 10]])
    # diffs: 1, 0, 2, 4 -> squares 1, 0, 4, 16 -> sum 21 -> mean 5.25
    assert mse(a, b) == pytest.approx(5.25)


def test_psnr_by_hand():
    a = np.zeros((2, 2))
    b = np.full((2, 2), 16.0)          # MSE = 256
    assert psnr(a, b) == pytest.approx(10 * np.log10(255 ** 2 / 256))
    assert psnr(a, a) == float("inf")


def test_iou_by_hand():
    p = np.array([[1, 1, 0], [0, 1, 0]])
    g = np.array([[1, 0, 0], [0, 1, 1]])
    # intersection = 2 ; union = 4  -> 0.5
    assert iou(p, g) == pytest.approx(0.5)
    assert dice(p, g) == pytest.approx(2 * 2 / (3 + 3))
    assert iou(np.zeros((2, 2)), np.zeros((2, 2))) == 1.0


def test_degrade_is_reproducible():
    img = np.full((8, 8), 100, np.uint8)
    for kind, lvl in [("gaussian", 20), ("salt_pepper", 0.1), ("speckle", 20), ("poisson", 0)]:
        assert np.array_equal(degrade(img, kind, lvl, 7), degrade(img, kind, lvl, 7))
    assert not np.array_equal(degrade(img, "gaussian", 20, 1), degrade(img, "gaussian", 20, 2))
