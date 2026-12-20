"""Lossless RLE and binary Huffman coding for segmentation masks."""

import struct

import numpy as np


def validate_mask(mask):
    """Validate a nonempty two-dimensional binary mask."""
    mask = np.asarray(mask)
    if mask.ndim != 2 or mask.size == 0:
        raise ValueError("Expected a nonempty 2D mask")
    if not np.all((mask == 0) | (mask == 1)):
        raise ValueError("Expected binary values")
    return mask.astype(np.uint8)


def rle_encode(mask):
    """Encode consecutive binary pixels as run lengths."""
    mask = validate_mask(mask)
    flat = mask.ravel()

    boundaries = np.flatnonzero(flat[1:] != flat[:-1]) + 1
    lengths = np.diff(np.r_[0, boundaries, flat.size])

    header = struct.pack(
        "<IIB", mask.shape[0], mask.shape[1], int(flat[0])
    )
    return header + lengths.astype("<u4").tobytes()


def rle_decode(data):
    """Reconstruct a binary mask from its run lengths."""
    if len(data) < 13 or (len(data) - 9) % 4:
        raise ValueError("Invalid RLE stream")

    height, width, first = struct.unpack("<IIB", data[:9])
    lengths = np.frombuffer(data[9:], dtype="<u4")

    if (
        not height or not width or first not in (0, 1)
        or np.any(lengths == 0)
        or int(lengths.sum(dtype=np.uint64)) != height * width
    ):
        raise ValueError("Invalid RLE lengths")

    values = (np.arange(len(lengths)) + first) % 2
    flat = np.repeat(values, lengths.astype(np.int64))

    return flat.astype(np.uint8).reshape(height, width)


def huffman_encode(mask):
    """Encode a binary mask using an optimal binary prefix code."""
    mask = validate_mask(mask)
    flat = mask.ravel()

    # For two symbols, optimal Huffman codes are one bit each.
    # A constant mask needs only its symbol and dimensions.
    if np.all(flat == flat[0]):
        mode = int(flat[0])
        payload = b""
    else:
        mode = 2
        payload = np.packbits(flat, bitorder="big").tobytes()

    header = struct.pack(
        "<IIB", mask.shape[0], mask.shape[1], mode
    )
    return header + payload


def huffman_decode(data):
    """Decode the binary Huffman representation exactly."""
    if len(data) < 9:
        raise ValueError("Invalid Huffman stream")

    height, width, mode = struct.unpack("<IIB", data[:9])
    size = height * width

    if not size:
        raise ValueError("Invalid dimensions")

    if mode in (0, 1):
        if len(data) != 9:
            raise ValueError("Unexpected payload")
        return np.full((height, width), mode, dtype=np.uint8)

    if mode != 2 or len(data[9:]) != (size + 7) // 8:
        raise ValueError("Invalid Huffman payload")

    bits = np.unpackbits(
        np.frombuffer(data[9:], dtype=np.uint8),
        bitorder="big"
    )
    return bits[:size].reshape(height, width)
