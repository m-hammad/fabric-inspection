"""Drawn cloth for the tests, so that they need no downloaded photos."""

from __future__ import annotations

import cv2
import numpy as np

SQUARE = np.array([[0.4, 0.4], [0.6, 0.4], [0.6, 0.6], [0.4, 0.6]])


def plain(height: int = 240, width: int = 320, seed: int = 1) -> np.ndarray:
    """Woven-looking cloth: fine stripes both ways, a little noise, and light from one side."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:height, 0:width]
    weave = 8 * np.sin(x * 1.3) + 8 * np.sin(y * 1.1)
    light = 40 * x / width
    grey = 120 + weave + light + rng.normal(0, 3, (height, width))
    return np.clip(np.stack([grey, grey * 0.95, grey * 0.85], axis=-1), 0, 255).astype(np.uint8)


def with_stain(photo: np.ndarray, outline: np.ndarray = SQUARE, shade: int = 30) -> np.ndarray:
    height, width = photo.shape[:2]
    points = np.round(outline * [width - 1, height - 1]).astype(np.int32)
    return cv2.fillPoly(photo.copy(), [points], (shade, shade, shade))
