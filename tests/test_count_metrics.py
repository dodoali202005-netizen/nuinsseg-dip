import numpy as np
import pytest

from src.metrics import instance_count, count_error


def test_instance_count_basic():
    labels = np.array([
        [0, 1, 1],
        [0, 2, 2],
        [3, 3, 0]
    ], dtype=np.uint16)

    assert instance_count(labels) == 3


def test_nonconsecutive_labels():
    labels = np.array([
        [0, 1, 1],
        [5, 5, 0],
        [166, 166, 0]
    ], dtype=np.uint16)

    assert instance_count(labels) == 3


def test_empty_mask():
    labels = np.zeros((5, 5), dtype=np.uint16)

    assert instance_count(labels) == 0


def test_touching_instances():
    labels = np.array([
        [1, 1, 2, 2],
        [1, 1, 2, 2]
    ], dtype=np.uint16)

    assert instance_count(labels) == 2


def test_large_instance_ids():
    labels = np.array([
        [0, 256],
        [500, 1000]
    ], dtype=np.uint16)

    assert instance_count(labels) == 3


def test_invalid_dimensions():
    with pytest.raises(ValueError):
        instance_count(np.zeros((3, 3, 3), dtype=np.uint16))


def test_invalid_float_labels():
    with pytest.raises(ValueError):
        instance_count(np.zeros((3, 3), dtype=float))


def test_negative_labels():
    with pytest.raises(ValueError):
        instance_count(np.array([[0, -1]]))


def test_count_error_exact():
    assert count_error(106, 106) == 0


def test_count_error_overcount():
    assert count_error(263, 106) == 157


def test_count_error_undercount():
    assert count_error(62, 106) == 44


def test_count_error_empty():
    assert count_error(0, 0) == 0


def test_count_error_negative():
    with pytest.raises(ValueError):
        count_error(-1, 106)