"""The two mandatory baselines (spec 3.3). Nuclei are DARK on bright H&E tissue,
so the foreground is 'below threshold'."""
import cv2
import numpy as np


def trivial_baseline(gray):
    """Fixed global threshold 127 on the raw grayscale image. Returns bool mask."""
    return gray < 127


def simple_baseline(gray):
    """Otsu threshold followed by one 3x3 opening. Returns bool mask."""
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    kernel = np.ones((3, 3), np.uint8)
    opened = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
    return opened > 0
