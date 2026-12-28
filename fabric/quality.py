"""Is the photo good enough to judge? A model gives an answer for any picture, so ask this first."""

from __future__ import annotations

import cv2
import numpy as np

from fabric.config import Settings
from fabric.pixels import resize


def brightness(photo: np.ndarray) -> float:
    return float(cv2.cvtColor(photo, cv2.COLOR_RGB2GRAY).mean())


def sharpness(photo: np.ndarray) -> float:
    """How strongly neighbouring pixels differ, at a fixed size. Cloth is full of fine threads, so a
    sharp photo of it scores high and a shaken one low. Divided by the brightness, because a
    darker photo has smaller differences."""
    grey = cv2.cvtColor(resize(photo, 640), cv2.COLOR_RGB2GRAY).astype(np.float32)
    return float(cv2.Laplacian(grey, cv2.CV_32F).std() / max(grey.mean(), 1.0) * 100)


def problem_with(photo: np.ndarray, settings: Settings) -> str | None:
    """What to tell the person who took the photo, or None when it is fine."""
    if min(photo.shape[:2]) < 200:
        return "The photo is too small. Use one with at least 200 pixels on each side."
    light = brightness(photo)
    if light < settings.darkest_ok:
        return "The photo is too dark. Add light and take it again."
    if light > settings.brightest_ok:
        return "The photo is too bright. Take it again without the flash or away from the lamp."
    if sharpness(photo) < settings.least_sharp_ok:
        return "The photo is blurred. Hold the phone still, tap the fault to focus and try again."
    return None
