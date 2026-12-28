from __future__ import annotations

import numpy as np
import pytest

from fabric.regions import Region
from fabric.scoring import (
    TrueFault,
    by_kind,
    draw,
    margin,
    score_photo,
    share_right,
    summarize,
)


def box(top: int, bottom: int, left: int, right: int) -> np.ndarray:
    mask = np.zeros((100, 100), bool)
    mask[top:bottom, left:right] = True
    return mask


FAULTS = [TrueFault("Hole", box(10, 30, 10, 30)), TrueFault("Slub", box(60, 70, 20, 80))]


def perfect(faults):
    return [Region.of(f.mask, 1.0, {f.kind: 1.0}) for f in faults]


def test_a_perfect_finder_scores_100_percent():
    clean = score_photo("b", "b", [], [])
    total = summarize([score_photo("a", "a", FAULTS, perfect(FAULTS)), clean])
    for measure in ("found", "found_at_half", "marks_right", "balance", "fit", "named_right"):
        assert total[measure] == 1.0, measure
    assert total["false_alarms_per_photo"] == 0


def test_an_empty_finder_scores_0_percent():
    total = summarize([score_photo("a", "a", FAULTS, [])])
    assert total["found"] == 0 and total["balance"] == 0 and total["fit"] == 0
    assert total["marks_right"] is None  # it marked nothing, so there is nothing to judge


def test_marking_the_whole_photo_is_a_false_alarm():
    total = summarize([score_photo("a", "a", FAULTS, [Region.of(box(0, 100, 0, 100), 1.0)])])
    assert total["found"] == 0.0
    assert total["marks_right"] == 0.0
    assert total["balance"] == 0.0


@pytest.mark.parametrize(
    ("label", "mark", "found"),
    [
        (box(0, 30, 0, 30), box(0, 3, 0, 30), True),  # a tenth of the label is enough
        (box(0, 30, 0, 30), box(0, 2, 0, 30), False),
        (box(40, 44, 40, 44), box(37, 47, 37, 47), True),  # a mark around a tiny fault
        (box(40, 44, 40, 44), box(30, 60, 30, 60), False),  # it could be anywhere in there
    ],
)
def test_a_tenth_is_enough_but_less_is_not(label, mark, found):
    score = score_photo("a", "a", [TrueFault("Hole", label)], [Region.of(mark, 1.0)])
    assert score.found == [found] and score.false_alarms == (not found)


def test_the_usual_strict_limit_is_reported_too():
    fault = [TrueFault("Hole", box(0, 30, 0, 30))]
    scores = [score_photo("a", "a", fault, [Region.of(box(0, n, 0, 30), 1.0)]) for n in (14, 15)]
    total = summarize(scores)
    assert total["found"] == 1.0 and total["found_at_half"] == 0.5


def test_the_name_comes_from_the_mark_with_the_largest_overlap():
    fault = [TrueFault("Hole", box(0, 30, 0, 30))]
    marks = [
        Region.of(box(0, 5, 0, 30), 1.0, {"Slub": 1.0}),
        Region.of(box(10, 30, 0, 30), 1.0, {"Hole": 0.8, "Slub": 0.2}),
    ]
    score = score_photo("a", "a", fault, marks)
    assert score.named == ["Hole"] and score.name_certainty == [0.8]


def test_a_method_without_names_gets_no_name_score():
    total = summarize([score_photo("a", "a", FAULTS, [Region.of(f.mask, 1.0) for f in FAULTS])])
    assert total["found"] == 1.0 and total["named_right"] is None


def test_noise_on_clean_cloth_counts_against_the_method():
    scores = [
        score_photo("a", "a", [], [Region.of(box(0, 5, 0, 5), 0.6)]),
        score_photo("b", "b", [], []),
    ]
    total = summarize(scores)
    assert total["quiet_when_clean"] == 0.5 and total["false_alarms_per_photo"] == 0.5


def test_results_per_kind_of_fault():
    table = by_kind([score_photo("a", "a", FAULTS, perfect(FAULTS[:1]))])
    assert table["Hole"] == {"faults": 1, "found": 1.0, "named_right": 1.0}
    assert table["Slub"] == {"faults": 1, "found": 0.0, "named_right": None}


def test_the_margin_redraws_groups_not_photos():
    """Twenty photos of the same piece of cloth are one piece of evidence, not twenty."""
    hit = score_photo("a", "same", FAULTS, perfect(FAULTS))
    miss = score_photo("b", "other", FAULTS, [])
    measure = lambda s: summarize(s)["found"]  # noqa: E731
    low, high = margin([hit] * 20 + [miss], measure, rounds=200)
    assert low == 0.0 and high == 1.0


def test_an_outline_becomes_a_mask():
    mask = draw(np.array([[0.25, 0.5], [0.75, 0.5], [0.75, 1.0], [0.25, 1.0]]), 100, 200)
    assert mask.shape == (100, 200)
    assert mask.mean() == pytest.approx(0.25, abs=0.02)


def test_a_hairline_fault_does_not_disappear():
    assert draw(np.array([[0.1, 0.5], [0.9, 0.5], [0.9, 0.5005]]), 100, 200).sum() > 100


def test_the_margin_covers_the_share():
    right = {f"p{i}": i % 3 != 0 for i in range(60)}
    row = share_right(right, {k: k for k in right})
    assert row["low"] < row["right"] < row["high"] and row["photos"] == 60
