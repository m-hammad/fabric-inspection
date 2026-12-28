"""Training examples: random pieces of the photos, changed a little every time.

Each example is a square piece of one photo, turned and scaled slightly, with other colours and
light. So 674 photos become an endless stream in which nothing looks exactly the same twice.

Half of the examples also get a fault from ANOTHER factory's photo (`move_fault`). In the photo set
a factory nearly gives the fault away: one has almost only knots. After moving, a knot can sit on
any factory's cloth, so the cloth is no hint any more and the network has to look at the fault.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import cv2
import numpy as np

from fabric.baseline import oddness, slow_light
from fabric.data.photos import Fault, Photo

STRIDE = 4  # the networks give one answer for every cell of 4 x 4 pixels
SIDE = 320  # pixels of an example
CELLS = SIDE // STRIDE


@dataclass
class Example:
    photo: np.ndarray  # SIDE x SIDE x RGB, 0 to 255
    cover: np.ndarray  # per cell: how much of it is fault, 0 to 1
    kind: np.ndarray  # per cell: number of the kind of fault, 0 where there is none
    share: np.ndarray  # per cell: weight for learning the name; every fault adds up to 1
    inside: np.ndarray  # per cell: 1 on the photo, 0 beyond its edge


class CropMaker:
    def __init__(
        self,
        photos: Sequence[Photo],
        pixels: Callable[[Photo], np.ndarray],
        kinds: Sequence[str],
        *,
        moved: float = 0.5,
    ) -> None:
        self.photos, self.pixels, self.kinds, self.moved = list(photos), pixels, list(kinds), moved
        # Kinds, and near-identical photos, are drawn evenly: 5 photos of one spot count as one.
        self.faults: dict[str, dict[str, list[tuple[Photo, Fault]]]] = {}
        for photo in self.photos:
            for fault in photo.faults:
                groups = self.faults.setdefault(fault.kind, {})
                groups.setdefault(photo.group, []).append((photo, fault))

    def make(self, rng: np.random.Generator) -> Example:
        if rng.random() < self.moved:
            photo, fault = self.any_fault(rng)
            others = [p for p in self.photos if p.factory != photo.factory]
            if others:
                base = self.piece(others[rng.integers(len(others))], None, rng)
                base = move_fault(base, self.piece(photo, fault, rng))
                return recoloured(base, rng)
        if rng.random() < 0.75:
            photo, fault = self.any_fault(rng)
        else:
            photo, fault = self.photos[rng.integers(len(self.photos))], None
        return recoloured(self.piece(photo, fault, rng), rng)

    def any_fault(self, rng: np.random.Generator) -> tuple[Photo, Fault]:
        kinds = list(self.faults)
        groups = list(self.faults[kinds[rng.integers(len(kinds))]].values())
        choices = groups[rng.integers(len(groups))]
        return choices[rng.integers(len(choices))]

    def piece(self, photo: Photo, around: Fault | None, rng: np.random.Generator) -> Example:
        """A square piece of the photo; with `around`, one that shows (a part of) that fault."""
        pixels = self.pixels(photo)
        size = np.array([pixels.shape[1], pixels.shape[0]], np.float64)
        scale = np.exp(rng.uniform(np.log(0.7), np.log(1.5)))
        half = SIDE / 2 / scale  # half the side of the piece, in the photo's own pixels
        if around is None:
            centre = rng.random(2) * size
        else:
            corner, opposite = around.outline.min(0) * size, around.outline.max(0) * size
            centre = rng.uniform(corner, opposite) + rng.uniform(-0.7, 0.7, 2) * half
        centre = np.where(size > 2 * half, centre.clip(half, size - half), size / 2)

        angle = np.radians(rng.uniform(-12, 12))
        turn = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
        # Mirroring keeps a horizontal line horizontal. A quarter turn would not: it would make a
        # "line along the cloth" look like a "line across the cloth", which has another name.
        turn = scale * turn @ np.diag(rng.choice([-1.0, 1.0], 2))
        matrix = np.column_stack([turn, SIDE / 2 - turn @ centre])

        how = {"flags": cv2.INTER_LINEAR, "borderMode": cv2.BORDER_REFLECT_101}
        view = cv2.warpAffine(np.asarray(pixels), matrix, (SIDE, SIDE), **how)
        inside = cv2.warpAffine(np.ones(pixels.shape[:2], np.float32), matrix, (SIDE, SIDE))
        return label(view, in_cells(inside) > 0.99, photo.faults, size, matrix, self.kinds)


def in_cells(mask: np.ndarray) -> np.ndarray:
    return cv2.resize(mask, (CELLS, CELLS), interpolation=cv2.INTER_AREA)


def label(view, inside, faults: Sequence[Fault], size, matrix, kinds: Sequence[str]) -> Example:
    cover = np.zeros((CELLS, CELLS), np.float32)
    kind = np.zeros((CELLS, CELLS), np.int64)
    share = np.zeros((CELLS, CELLS), np.float32)
    # Large faults first, so that a hole at the end of a dropped stitch keeps its own name.
    for fault in sorted(faults, key=lambda f: f.area, reverse=True):
        corners = (fault.outline * size) @ matrix[:, :2].T + matrix[:, 2]
        drawn = np.zeros((SIDE, SIDE), np.float32)
        # Coordinates in 1/16 of a pixel: hairlines keep their place.
        cv2.fillPoly(drawn, [np.round(corners * 16).astype(np.int32)], 1.0, cv2.LINE_8, 4)
        mine = in_cells(drawn) * inside
        if not mine.any():
            continue
        on_top = mine > 0
        cover = np.maximum(cover, mine)
        kind[on_top] = kinds.index(fault.kind)
        share[on_top] = (mine / mine.sum())[on_top]
    return Example(view, cover, kind, share, inside.astype(np.float32))


def cloth_colour(view: np.ndarray, fault: np.ndarray) -> np.ndarray:
    """The slowly changing colour of the cloth itself, guessed from around the fault."""
    beside = 1 - fault
    weight = np.maximum(slow_light(beside, SIDE / 12), 1e-3)
    return slow_light(view * beside[..., None], SIDE / 12) / weight[..., None]


def move_fault(base: Example, other: Example) -> Example:
    """Puts the faults of `other` onto the cloth of `base`.

    Most labels are only rectangles with a lot of plain cloth inside. Copying a whole rectangle
    would bring the other factory's cloth along. So only the pixels that really stand out (by the
    simple method's measure) are moved, and what is moved is the difference to their own cloth.
    """
    marked = cv2.resize(other.cover, (SIDE, SIDE), interpolation=cv2.INTER_LINEAR)
    rectangle = (marked > 0.02).astype(np.float32)
    stands_out = np.clip((oddness(other.photo) - 0.30) / 0.25, 0, 1) * rectangle
    visible = cv2.GaussianBlur(cv2.dilate(stands_out, np.ones((5, 5), np.uint8)), (0, 0), 1.5)
    theirs, ours = other.photo.astype(np.float32), base.photo.astype(np.float32)
    difference = theirs - cloth_colour(theirs, rectangle)
    our_cloth = cloth_colour(ours, np.zeros_like(rectangle))
    amount = visible[..., None]
    photo = ours * (1 - amount) + (our_cloth + difference) * amount

    seen = in_cells(visible)
    moved = other.cover * base.inside * other.inside
    if (seen * moved).sum() < 0.05 * moved.sum():
        return base  # hardly anything stood out, so there is nothing to see on the new cloth
    on_top = moved > base.cover
    return Example(
        photo=photo.clip(0, 255).astype(np.uint8),
        cover=np.maximum(base.cover, moved),
        kind=np.where(on_top, other.kind, base.kind),
        share=np.where(on_top, other.share, base.share),
        inside=base.inside,
    )


def recoloured(example: Example, rng: np.random.Generator) -> Example:
    """Other colours, light and sharpness: what differs between phones, lamps and dye lots."""
    photo = example.photo.astype(np.float32)
    if rng.random() < 0.15:
        photo[:] = photo.mean(axis=2, keepdims=True)
    photo *= rng.uniform(0.85, 1.15, 3).astype(np.float32)
    middle = photo.mean()
    photo = (photo - middle) * rng.uniform(0.7, 1.35) + middle * rng.uniform(0.6, 1.35)
    across = np.linspace(-1, 1, SIDE, dtype=np.float32)
    light = across[None] * rng.uniform(-20, 20) + across[:, None] * rng.uniform(-20, 20)
    photo += light[..., None]
    if rng.random() < 0.25:
        photo = cv2.GaussianBlur(photo, (0, 0), rng.uniform(0.4, 1.4))
    if rng.random() < 0.3:
        photo += rng.normal(0, rng.uniform(2, 8), photo.shape).astype(np.float32)
    photo = photo.clip(0, 255).astype(np.uint8)
    if rng.random() < 0.3:
        quality = [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(40, 95))]
        photo = cv2.imdecode(cv2.imencode(".jpg", photo, quality)[1], cv2.IMREAD_COLOR)
    example.photo = photo
    return example
