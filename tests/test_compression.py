"""Test exact reconstruction of compressed binary masks."""

import numpy as np
import pytest

from src.compression import (
    rle_encode,
    rle_decode,
    huffman_encode,
    huffman_decode,
)


MASKS = [
    np.zeros((32, 32), dtype=np.uint8),
    np.ones((32, 32), dtype=np.uint8),
    np.indices((32, 32)).sum(axis=0) % 2,
    np.random.default_rng(42).integers(0, 2, (31, 37)),
    np.array([[0, 1, 1, 0, 1]]),
    np.array([[1]]),
]


@pytest.mark.parametrize("mask", MASKS)
def test_rle_roundtrip(mask):
    decoded = rle_decode(rle_encode(mask))
    np.testing.assert_array_equal(decoded, mask)


@pytest.mark.parametrize("mask", MASKS)
def test_huffman_roundtrip(mask):
    decoded = huffman_decode(huffman_encode(mask))
    np.testing.assert_array_equal(decoded, mask)


@pytest.mark.parametrize("encode", [rle_encode, huffman_encode])
def test_invalid_mask(encode):
    with pytest.raises(ValueError):
        encode(np.array([[0, 2]]))


@pytest.mark.parametrize("decode", [rle_decode, huffman_decode])
def test_invalid_stream(decode):
    with pytest.raises(ValueError):
        decode(b"")
