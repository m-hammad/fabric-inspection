"""Smaller copies of the photos, so that training doesn't unpack a full photo for every example.

They are stored without compression: reading a part of one takes a millisecond instead of thirty.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np

from fabric.data.photos import Photo
from fabric.pixels import read_photo, resize

LONGER_SIDE = 768  # the finder sees every photo at this size; see docs/DECISIONS.md


def small_copy(photo: Photo, folder: Path, longer_side: int = LONGER_SIDE) -> np.ndarray:
    """Height x width x RGB. Made on first use; parts are read from disk only when needed."""
    file = folder / "prepared" / str(longer_side) / f"{photo.id}.npy"
    if not file.is_file():
        file.parent.mkdir(parents=True, exist_ok=True)
        part = file.with_suffix(".part")
        with part.open("wb") as out:
            np.save(out, resize(read_photo(photo.path), longer_side))
        part.replace(file)  # a stopped run never leaves half a file behind
    return np.load(file, mmap_mode="r")


def prepare(photos: Sequence[Photo], folder: Path) -> int:
    """Makes all copies. Returns their total size in megabytes."""
    return round(sum(small_copy(p, folder).nbytes for p in photos) / 1e6)
