"""A tiny photo set for the tests: drawn cloth from four made-up factories."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from fabric.data.photos import Fault, Photo
from tests.cloth import plain, with_stain

KINDS = ("Knot", "Oil Spot", "Setup")


def square(left: float, top: float, side: float) -> np.ndarray:
    return np.array(
        [[left, top], [left + side, top], [left + side, top + side], [left, top + side]]
    )


def a_photo(number: int, split: str = "train", faults: int = 1) -> tuple[Photo, np.ndarray]:
    """Each factory has cloth of its own shade and mostly one kind of fault, as in the real set."""
    rng = np.random.default_rng(number)
    factory = number % 3
    cloth = plain(480, 640, seed=number) // 2 + 30 * factory
    outlines = [square(*rng.uniform(0.1, 0.7, 2), 0.15) for _ in range(faults)]
    for outline in outlines:
        cloth = with_stain(cloth, outline, shade=10)
    photo = Photo(
        id=f"p{number}",
        path=Path(f"p{number}.jpg"),
        split=split,
        factory=f"F{factory + 1}",
        phone="drawn",
        group=f"g{number}",
        width=640,
        height=480,
        faults=tuple(Fault(KINDS[factory], o, False) for o in outlines),
    )
    return photo, cloth


def a_set(train: int = 12, validation: int = 6) -> tuple[list[Photo], dict[str, np.ndarray]]:
    made = [a_photo(i) for i in range(train)]
    made += [a_photo(100 + i, "validation") for i in range(validation)]
    return [photo for photo, _ in made], {photo.id: cloth for photo, cloth in made}
