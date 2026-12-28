"""Phase 3's hard tests: does the finder read the fault, or does it recognise the factory?"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace

import numpy as np

from fabric.comparing import Maps, Pixels
from fabric.data.photos import Photo
from fabric.finder.crops import CropMaker, Example, move_fault
from fabric.finder.evaluate import maps_of
from fabric.finder.model import FaultFinder
from fabric.finder.shortcut import boxes_of


def names_on_plain_cloth(
    photos: Sequence[Photo], maps: Sequence[Maps], kinds: Sequence[str]
) -> dict[str, float]:
    """Asks for a name where there is only cloth.

    The network has to give some name everywhere. If the name it gives to plain cloth is often the
    fault that is somewhere else on the photo, it recognises the factory. Without any such hint it
    would be right in about 1 of 9 photos.
    """
    right, certainty = [], []
    for photo, each in zip(photos, maps, strict=True):
        if len(photo.kinds) != 1:
            continue
        height, width = (side // each.stride for side in each.fault.shape)
        cloth = np.ones((height, width), bool)
        for left, top, across, down in boxes_of(photo, (height, width), margin=0.06):
            cloth[top:down, left:across] = False
        if cloth.mean() < 0.1:
            continue
        names = each.names[:, :height, :width]
        average = names[:, cloth].astype(np.float64).mean(axis=1)
        right.append(kinds[int(average.argmax())] == photo.kinds[0])
        certainty.append(average.max())
    return {
        "photos": len(right),
        "named_like_the_hidden_fault": float(np.mean(right)),
        "average_certainty": float(np.mean(certainty)),
    }


def usual_kinds(photos: Sequence[Photo], at_least: float = 0.05) -> dict[str, set[str]]:
    """The kinds of fault on at least 1 in 20 photos of each factory."""
    result: dict[str, set[str]] = {}
    for factory in {p.factory for p in photos}:
        own = [p for p in photos if p.factory == factory]
        kinds = {k for p in own for k in p.kinds}
        result[factory] = {
            k for k in kinds if sum(k in p.kinds for p in own) >= at_least * len(own)
        }
    return result


def names_after_moving(
    finder: FaultFinder,
    photos: Sequence[Photo],
    pixels: Pixels,
    kinds: Sequence[str],
    usual: dict[str, set[str]],
    *,
    count: int = 300,
) -> dict[str, float]:
    """Moves faults onto cloth from another factory, where that kind of fault isn't usual, and
    asks for their names.

    A finder that reads the fault keeps the name. One that reads the cloth answers with a kind that
    is usual for the cloth's own factory. The faults are moved in the same way as in training, so
    a finder that was trained with moved faults has practised this: the photos are new to it, the
    way of moving isn't.
    """
    maker = CropMaker(photos, pixels, kinds)
    rng = np.random.default_rng(11)
    like_fault = like_cloth = moved_faults = 0
    for _ in range(5 * count):  # some faults hardly stand out and can't be moved
        if moved_faults == count:
            break
        photo, fault = maker.any_fault(rng)
        others = [
            p for p in photos if p.factory != photo.factory and fault.kind not in usual[p.factory]
        ]
        if not others:
            continue
        cloth, base = plain_piece(maker, others, rng)
        moved = move_fault(base, maker.piece(replace(photo, faults=(fault,)), fault, rng))
        if not moved.cover.any():
            continue
        moved_faults += 1
        name = kinds[int(name_shares(finder, moved).argmax())]
        like_fault += name == fault.kind
        like_cloth += name in usual[cloth.factory]
    return {
        "moved_faults": moved_faults,
        "named_like_the_fault": like_fault / max(1, moved_faults),
        "named_like_the_cloth": like_cloth / max(1, moved_faults),
    }


def plain_piece(
    maker: CropMaker, photos: Sequence[Photo], rng: np.random.Generator
) -> tuple[Photo, Example]:
    """A piece of cloth without any fault, and the photo it comes from."""
    for _ in range(200):
        photo = photos[rng.integers(len(photos))]
        piece = maker.piece(photo, None, rng)
        if not piece.cover.any() and piece.inside.min() == 1:
            return photo, piece
    raise ValueError("these photos have no piece of plain cloth that is large enough")


def name_shares(finder: FaultFinder, example: Example) -> np.ndarray:
    """The average of each name map over the labelled fault."""
    names = maps_of(finder, example.photo).names
    return (names * example.cover).sum((1, 2)) / example.cover.sum()
