from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from fabric.data.same_cloth import ALIKE, clean_set, groups_of, likeness, report
from tests.cloth import with_stain
from tests.photos import a_photo, square


def piece_of_cloth(seed: int) -> np.ndarray:
    """No two threads are equally thick, so every piece has a pattern of its own."""
    rng = np.random.default_rng(seed)
    down, across = (rng.normal(0, 14, n).repeat(8) for n in (80, 60))
    grey = 120 + down[None, :] + across[:, None] + rng.normal(0, 3, (480, 640))
    return grey[..., None].repeat(3, axis=2).clip(0, 255).astype(np.uint8)


def test_the_same_cloth_is_recognised_in_other_colours_and_with_another_fault():
    cloth, other = piece_of_cloth(0), piece_of_cloth(1)
    recoloured = (cloth * [0.9, 0.6, 1.1] + 20).clip(0, 255).astype(np.uint8)
    stained = with_stain(cloth, square(0.4, 0.4, 0.1), shade=10)
    darker_below = (cloth * np.linspace(1, 0.4, len(cloth))[:, None, None]).astype(np.uint8)
    pictures = {"a": cloth, "b": recoloured, "c": stained, "d": darker_below, "e": other}
    photos = [replace(a_photo(0)[0], id=name) for name in pictures]
    alike = likeness(photos, lambda p: pictures[p.id])
    assert alike[0, 1:4].min() > ALIKE  # other colours, another fault, a shadow
    assert alike[0, 4] < ALIKE / 2  # another piece of the same kind of cloth


def test_links_pass_through_other_photos():
    linked = np.eye(5, dtype=bool)
    for a, b in ((0, 3), (3, 4), (1, 2)):
        linked[a, b] = linked[b, a] = True
    assert groups_of(linked).tolist() == [0, 1, 1, 0, 0]


@pytest.fixture
def mixed_up():
    """Three pieces of cloth: one in all splits, one only in training, one in two splits."""
    cloth = {name: piece_of_cloth(n) for n, name in enumerate("xyz")}
    where = (("x", "train"), ("x", "validation"), ("x", "test"), ("y", "train"), ("y", "train"))
    where += (("z", "train"), ("z", "validation"))
    photos = [
        replace(a_photo(0)[0], id=f"{name}{i}", split=split, group=f"g{i}")
        for i, (name, split) in enumerate(where)
    ]
    return photos, lambda p: cloth[p.id[0]]


def test_the_test_photos_stay_and_their_twins_go(mixed_up, tmp_path):
    found = clean_set(*mixed_up, tmp_path)
    assert [p.id for p in found.left_out] == ["x0", "x1", "z5"]
    assert [p.id for p in found.photos] == ["x2", "y3", "y4", "z6"]
    assert found.photos[1].group == found.photos[2].group != found.photos[0].group
    summary = report(found, mixed_up[0], found.alike)
    assert summary["left_out"] == {"train": 2, "validation": 1}
    assert summary["pairs_above_the_limit_across_splits"] == 4
    assert summary["of_these_above_the_limit"] == []


def test_the_comparison_is_remembered(mixed_up, tmp_path):
    photos, pixels = mixed_up
    first = clean_set(photos, pixels, tmp_path)

    def never(photo):
        raise AssertionError("should not be opened again")

    again = clean_set(photos, never, tmp_path)
    assert (again.photos, again.left_out) == (first.photos, first.left_out)
