import cv2
import numpy as np
import pytest

from src.segmentation import point_response, line_response


rng = np.random.default_rng(42)

IMAGE = rng.integers(
    0, 256, (32, 32), dtype=np.uint8
)


def test_point_against_opencv():

    kernel = np.array([
        [-1, -1, -1],
        [-1,  8, -1],
        [-1, -1, -1]
    ], dtype=float)

    expected = np.abs(cv2.filter2D(
        IMAGE.astype(float),
        cv2.CV_64F,
        kernel,
        borderType=cv2.BORDER_REFLECT_101
    ))

    np.testing.assert_allclose(
        point_response(IMAGE),
        expected,
        atol=1e-9,
        rtol=0
    )


@pytest.mark.parametrize("direction,kernel", [
    ("horizontal", [
        [-1, -1, -1],
        [2, 2, 2],
        [-1, -1, -1]
    ]),
    ("vertical", [
        [-1, 2, -1],
        [-1, 2, -1],
        [-1, 2, -1]
    ]),
    ("diagonal_45", [
        [-1, -1, 2],
        [-1, 2, -1],
        [2, -1, -1]
    ]),
    ("diagonal_135", [
        [2, -1, -1],
        [-1, 2, -1],
        [-1, -1, 2]
    ])
])
def test_line_against_opencv(direction, kernel):

    expected = np.abs(cv2.filter2D(
        IMAGE.astype(float),
        cv2.CV_64F,
        np.array(kernel, dtype=float),
        borderType=cv2.BORDER_REFLECT_101
    ))

    np.testing.assert_allclose(
        line_response(IMAGE, direction),
        expected,
        atol=1e-9,
        rtol=0
    )


def test_point_hand_example():

    image = np.zeros((5, 5), dtype=np.uint8)
    image[2, 2] = 100

    assert point_response(image)[2, 2] == 800


def test_horizontal_hand_example():

    image = np.zeros((5, 5), dtype=np.uint8)
    image[2, :] = 100

    assert line_response(
        image, "horizontal"
    )[2, 2] == 600

    assert line_response(
        image, "vertical"
    )[2, 2] == 0


def test_vertical_hand_example():

    image = np.zeros((5, 5), dtype=np.uint8)
    image[:, 2] = 100

    assert line_response(
        image, "vertical"
    )[2, 2] == 600


def test_constant_image():

    image = np.full((5, 5), 100, dtype=np.uint8)

    assert np.all(point_response(image) == 0)

    for direction in [
        "horizontal",
        "vertical",
        "diagonal_45",
        "diagonal_135"
    ]:
        assert np.all(
            line_response(image, direction) == 0
        )


def test_invalid_direction():

    with pytest.raises(ValueError):
        line_response(IMAGE, "invalid")