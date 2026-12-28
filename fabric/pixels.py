"""Reading and resizing photos: the same way for training, for testing and in the app."""

from __future__ import annotations

import io
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

# What phones and browsers send. Fewer formats also mean less code that a crafted file can reach.
FORMATS = ("JPEG", "PNG", "WEBP")
# Pillow refuses a picture with more than twice this many pixels: it would fill the memory.
Image.MAX_IMAGE_PIXELS = 50_000_000


class NotAPhoto(ValueError):
    """The file can't be read as a photo."""


def read_photo(source: Path | bytes) -> np.ndarray:
    """Height x width x RGB, turned the way the photographer held the phone."""
    try:
        file = io.BytesIO(source) if isinstance(source, bytes) else source
        with Image.open(file, formats=FORMATS) as image:
            return np.asarray(ImageOps.exif_transpose(image).convert("RGB"))
    # A damaged file can fail in many ways, not only with Pillow's own error.
    except (OSError, SyntaxError, ValueError, RuntimeError, Image.DecompressionBombError) as error:
        raise NotAPhoto("This file can't be read as a photo.") from error


def resize(photo: np.ndarray, longer_side: int) -> np.ndarray:
    """Scales the photo so that its longer side has this many pixels (never enlarges it)."""
    height, width = photo.shape[:2]
    scale = longer_side / max(height, width)
    if scale >= 1:
        return photo
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    return cv2.resize(photo, size, interpolation=cv2.INTER_AREA)


def pad(photo: np.ndarray, multiple: int) -> np.ndarray:
    """Adds a mirrored edge at the right and bottom, because the network halves the size a few
    times and needs sides that divide evenly."""
    height, width = photo.shape[:2]
    down, right = -height % multiple, -width % multiple
    return cv2.copyMakeBorder(photo, 0, down, 0, right, cv2.BORDER_REFLECT_101)


def save_jpeg(photo: np.ndarray, path: Path, quality: int = 88) -> None:
    """Without the hidden details a phone adds to a photo, such as where it was taken."""
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(photo).save(path, "JPEG", quality=quality)
