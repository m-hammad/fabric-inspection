"""Finds photos of the same piece of cloth, and takes them out of the training.

The authors of the main photo set kept near-identical photos on one side of the split. But the set
also holds the same scene in other colours, and the same piece of cloth with another fault on it,
and those do cross the split. A model could score on them by remembering the cloth. So:

- a training photo is left out when its cloth is also in the validation or test photos;
- a validation photo is left out when its cloth is also in the test photos;
- the test photos stay exactly as published.

What is compared is the fine structure of the cloth: each photo becomes a small grey picture, the
light and slow shadows are taken out, and strong contrasts are capped so that the fault doesn't
outweigh the cloth. Photos of the same fault from another angle are NOT found this way.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import cv2
import numpy as np

from fabric.data.photos import Photo

# Photos from two different factories can't show the same piece of cloth. Of all such pairs, only
# the ones with a photo that is in the set twice (under two factories) are more alike than this.
# Pairs just above the limit do show the same cloth, by eye. See reports/phase1/photos.json.
ALIKE = 0.4


@dataclass(frozen=True)
class CleanSet:
    photos: list[Photo]  # what is left, with groups that hold all photos of one piece of cloth
    left_out: list[Photo]
    alike: np.ndarray  # every published photo compared with every other


def fine_structure(pixels: np.ndarray) -> np.ndarray:
    grey = cv2.cvtColor(np.asarray(pixels), cv2.COLOR_RGB2GRAY)
    small = cv2.resize(grey, (64, 64), interpolation=cv2.INTER_AREA).astype(np.float32)
    small -= cv2.GaussianBlur(small, (0, 0), 2)
    middle = np.median(small)
    usual = 1.48 * np.median(np.abs(small - middle)) + 1e-6  # like the standard deviation
    capped = ((small - middle) / usual).clip(-2, 2)
    return ((capped - capped.mean()) / (capped.std() + 1e-6)).ravel()


def likeness(photos: Sequence[Photo], pixels: Callable[[Photo], np.ndarray]) -> np.ndarray:
    """1 for the same picture, about 0 for two pictures that have nothing in common."""
    rows = np.stack([fine_structure(pixels(p)) for p in photos])
    return rows @ rows.T / rows.shape[1]


def groups_of(linked: np.ndarray) -> np.ndarray:
    """Photos that are linked, directly or through others, get the same number."""
    number = np.arange(len(linked))
    while True:
        lowest = np.array([number[row].min() for row in linked])
        if np.array_equal(lowest, number):
            return number
        number = lowest


def clean(photos: Sequence[Photo], alike: np.ndarray) -> CleanSet:
    published = np.array([p.group for p in photos])
    number = groups_of((alike > ALIKE) | (published[:, None] == published[None]))
    splits: dict[int, set[str]] = {}
    for photo, group in zip(photos, number, strict=True):
        splits.setdefault(int(group), set()).add(photo.split)
    kept, left_out = [], []
    for photo, group in zip(photos, number, strict=True):
        also_in = splits[int(group)]
        later = {"train": {"validation", "test"}, "validation": {"test"}, "test": set()}
        leaks = also_in & later[photo.split]
        (left_out if leaks else kept).append(replace(photo, group=f"cloth-{group}"))
    return CleanSet(kept, left_out, alike)


def clean_set(
    photos: Sequence[Photo], pixels: Callable[[Photo], np.ndarray], folder: Path
) -> CleanSet:
    """Compares all photos once and remembers the likeness in the data folder."""
    file = folder / "prepared" / "likeness.npz"
    names = [p.id for p in photos]
    if file.is_file():
        with np.load(file) as saved:
            if list(saved["names"]) == names:
                return clean(photos, saved["alike"])
    alike = likeness(photos, pixels)
    file.parent.mkdir(parents=True, exist_ok=True)
    np.savez(file, names=np.array(names), alike=alike)
    return clean(photos, alike)


def report(found: CleanSet, published: Sequence[Photo], alike: np.ndarray) -> dict:
    """For reports/phase1/photos.json. `published`: all photos as the authors grouped them."""
    all_photos = [*found.photos, *found.left_out]
    factory, split, group = (
        np.array([getattr(p, what) for p in published]) for what in ("factory", "split", "group")
    )
    linked = np.triu(alike > ALIKE, 1)
    impossible = linked & (factory[:, None] != factory[None])
    return {
        "limit": ALIKE,
        "least_alike_pair_the_authors_grouped": float(
            alike[(group[:, None] == group[None]) & ~np.eye(len(group), dtype=bool)].min(
                initial=1.0
            )
        ),
        "pairs_from_different_factories": int(np.triu(factory[:, None] != factory[None], 1).sum()),
        "of_these_above_the_limit": [
            [published[a].id, published[b].id, float(alike[a, b])]
            for a, b in np.argwhere(impossible)
        ],
        "pairs_above_the_limit_across_splits": int(
            (linked & (split[:, None] != split[None])).sum()
        ),
        "groups_by_the_authors": len(set(group)),
        "groups_by_our_check": len({p.group for p in all_photos}),
        "left_out": dict(Counter(p.split for p in found.left_out)),
        "left_out_by_kind": dict(Counter(k for p in found.left_out for k in p.kinds)),
        "photos_left": dict(Counter(p.split for p in found.photos)),
        "names": sorted(p.id for p in found.left_out),
    }


def example_pairs(
    found: CleanSet, pixels: Callable[[Photo], np.ndarray], count: int = 3
) -> np.ndarray | None:
    """Pairs for the README: left a training photo that was left out, right its twin in the
    validation photos. Never shows a test photo."""
    twins = {p.group: p for p in found.photos if p.split == "validation"}
    pairs, kinds = [], set()
    for photo in found.left_out:
        if photo.split == "train" and photo.group in twins and photo.kinds not in kinds:
            kinds.add(photo.kinds)
            sides = [
                cv2.resize(np.asarray(pixels(p)), (384, 288)) for p in (photo, twins[photo.group])
            ]
            pairs.append(
                cv2.copyMakeBorder(
                    np.hstack(sides), 0, 8, 0, 0, cv2.BORDER_CONSTANT, value=(255,) * 3
                )
            )
    return np.vstack(pairs[:count]) if pairs else None
