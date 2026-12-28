from __future__ import annotations

import numpy as np
import pytest

from fabric.comparing import (
    Maps,
    Marking,
    choose_marking,
    choose_name_limit,
    grid,
    score,
    simple_method,
)
from fabric.scoring import PhotoScore, draw
from tests.photos import KINDS, a_photo, a_set


def perfect(photo, shape, certainty: float = 0.9) -> Maps:
    """What a perfect finder would answer: the labels themselves."""
    fault = np.full(shape, 0.05, np.float32)
    names = np.zeros((3, *shape), np.float32)
    for each in photo.faults:
        fault[draw(each.outline, *shape)] = certainty
        names[KINDS.index(each.kind)] = 1
    return Maps(fault, names)


@pytest.mark.parametrize("shape", [(480, 640), (128, 128)])
def test_a_perfect_answer_scores_everything_also_on_a_coarse_grid(shape):
    photo, _ = a_photo(1, faults=2)
    result = score(photo, perfect(photo, shape), KINDS, Marking(0.5, 0.0001))
    assert result.found == [True, True] and result.named == ["Oil Spot", "Oil Spot"]
    assert result.false_alarms == 0 and result.shared_area / result.joined_area > 0.9


def test_large_photos_are_compared_at_the_working_size():
    photo, _ = a_photo(0)
    large = type(photo)(**{**photo.__dict__, "width": 4032, "height": 3024})
    assert grid(photo) == (480, 640) and grid(large) == (576, 768)


def test_coarse_names_get_the_size_of_the_photo():
    names = np.zeros((3, 120, 160), np.float32)
    names[1, :60] = 1
    full = Maps(np.zeros((470, 640), np.float32), names, 4).full_names()
    assert full.shape == (3, 470, 640) and full[1, 100, 100] == 1 and full[1, 400, 100] == 0


def test_the_limits_suit_the_method():
    """This method is only 45% sure of its faults, but has noise at 25%: the limit goes between."""
    photos, _ = a_set(8, 0)
    maps = []
    for photo in photos:
        made = perfect(photo, (480, 640), certainty=0.45)
        made.fault[5:65, 5:65] = 0.25  # too large to be ignored as a speck
        maps.append(made)
    marking, tried = choose_marking(photos, maps)
    assert marking.mark_from in (0.3, 0.4) and len(tried) == 63


def test_the_simple_method_finds_drawn_stains():
    photo, cloth = a_photo(2)
    result = score(photo, simple_method(cloth), (), Marking(0.6, 0.0004))
    assert result.found == [True] and result.named == [None]


def test_names_are_shown_only_when_they_are_nearly_always_right():
    """Right from 60% certainty on, a coin toss below."""
    scores = [
        PhotoScore(
            photo=str(i),
            group=str(i),
            kinds=["Knot"],
            found=[True],
            named=["Knot" if certainty >= 0.6 or i % 2 else "Setup"],
            name_certainty=[certainty],
        )
        for i, certainty in enumerate(np.linspace(0.2, 0.99, 200))
    ]
    limit, rows = choose_name_limit(scores)
    assert limit == 0.6
    shown = [r["names_shown"] for r in rows]
    assert shown == sorted(shown, reverse=True)
