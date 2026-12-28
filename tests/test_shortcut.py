from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from fabric.finder.shortcut import (  # noqa: E402
    SIDE,
    covered,
    only_cloth,
    right_answers,
    train_classifier,
    whole,
)
from tests.photos import KINDS, a_photo, a_set  # noqa: E402

pytestmark = pytest.mark.train
RNG = np.random.default_rng(0)


@pytest.mark.parametrize("number", range(6))
def test_the_covered_fault_is_really_gone(number: int):
    """The drawn faults are nearly black; the cloth around them never is."""
    photo, cloth = a_photo(number)
    assert (whole(cloth, photo, RNG).mean(axis=2) < 25).any()
    assert not (covered(cloth, photo, RNG).mean(axis=2) < 25).any()


@pytest.mark.parametrize("number", range(6))
def test_plain_cloth_never_shows_a_fault(number: int):
    photo, cloth = a_photo(number, faults=2)
    for _ in range(5):
        view = only_cloth(cloth, photo, RNG)
        assert view.shape == (SIDE, SIDE, 3) and not (view.mean(axis=2) < 25).any()


def test_a_classifier_can_be_trained_and_asked():
    photos, cloth = a_set(6, 3)
    model = train_classifier(
        photos, lambda p: cloth[p.id], KINDS, whole, steps=2, batch=2, pretrained=False
    )
    answers = right_answers(model, photos, lambda p: cloth[p.id], KINDS, whole)
    assert set(answers) == set(cloth)
