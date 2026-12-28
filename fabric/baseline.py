"""The simple method to beat: no learning, only "a fault is a place unlike the rest of the cloth".

Good cloth repeats itself, so almost every small window of a photo looks alike. This method
describes each window by its colour and by how much it varies, compares it with the typical window
of the same photo, and calls the odd ones faults. It can't name a fault.
"""

from __future__ import annotations

import cv2
import numpy as np

WINDOWS = (0.015, 0.045)  # sizes of the windows, as shares of the photo's longer side


def slow_light(picture: np.ndarray, reach: float) -> np.ndarray:
    """What changes only slowly across the picture: a very strong blur, `reach` pixels wide.
    Made from a copy of an eighth of the size, which looks the same and is far quicker."""
    height, width = picture.shape[:2]
    small = cv2.resize(picture, None, fx=1 / 8, fy=1 / 8, interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (0, 0), reach / 8)
    return cv2.resize(small, (width, height), interpolation=cv2.INTER_LINEAR)


def oddness(photo: np.ndarray) -> np.ndarray:
    """How unlike the rest of the cloth each place is, from 0 to 1. photo: height x width x RGB."""
    longer = max(photo.shape[:2])
    colours = cv2.cvtColor(photo, cv2.COLOR_RGB2LAB).astype(np.float32)
    # Light falls off slowly across a phone photo; a fault is a sudden change.
    colours -= slow_light(colours, 0.12 * longer)
    worst = np.zeros(photo.shape[:2], np.float32)
    for size in WINDOWS:
        window = (max(3, round(size * longer)) | 1,) * 2
        average = cv2.blur(colours, window)
        variation = np.sqrt(np.maximum(cv2.blur(colours**2, window) - average**2, 0))
        for look in (*np.moveaxis(average, 2, 0), *np.moveaxis(variation, 2, 0)):
            typical = np.median(look)
            usual_distance = np.median(np.abs(look - typical)) + 0.15
            worst = np.maximum(worst, np.abs(look - typical) / usual_distance)
    return worst / (worst + 8.0)  # 0.5 means eight times the usual distance
