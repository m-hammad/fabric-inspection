from __future__ import annotations

from fabric.baseline import oddness
from fabric.regions import find_regions
from fabric.scoring import TrueFault, draw, score_photo
from tests.cloth import SQUARE, plain, with_stain


def test_a_stain_stands_out_from_the_cloth():
    photo = with_stain(plain())
    truth = [TrueFault("Oil Spot", draw(SQUARE, *photo.shape[:2]))]
    score = score_photo("a", "a", truth, find_regions(oddness(photo), 0.6))
    assert score.found == [True] and score.false_alarms == 0


def test_plain_cloth_with_uneven_light_stays_quiet():
    assert find_regions(oddness(plain()), 0.6) == []
