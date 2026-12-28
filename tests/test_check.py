"""`fabric check-model` itself runs in CI with the finished models. Here: does it notice?"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from fabric.check import load, pick, results, worse
from fabric.comparing import Maps, Marking, simple_method
from tests.photos import a_set


def test_a_drop_is_noticed_but_not_a_single_tipped_mark():
    before = {"faults": 20, "found": 16, "named_right": 14, "false_alarms": 5}
    assert worse("finder", before, before) == []
    assert worse("finder", before, before | {"found": 15, "false_alarms": 6}) == []
    assert worse("finder", before, before | {"found": 18, "false_alarms": 2}) == []
    assert worse("finder", before, before | {"found": 14}) == ["finder: found went from 16 to 14"]
    assert "false alarms" in worse("phone", before, before | {"false_alarms": 9})[0]


def test_the_chosen_photos_keep_their_labels(tmp_path: Path):
    photos, cloth = a_set(9, 0)
    count = pick(photos, lambda p: cloth[p.id], tmp_path)
    loaded, pixels = load(tmp_path)
    assert count == len(loaded) == 6  # two of each of the three kinds
    originals = {p.id: p for p in photos}
    for photo in loaded:
        assert photo.kinds == originals[photo.id].kinds
        assert np.allclose(
            photo.faults[0].outline, originals[photo.id].faults[0].outline, atol=1e-4
        )
        assert np.abs(pixels(photo).astype(int) - cloth[photo.id]).mean() < 6  # only JPEG losses


def test_a_blind_model_fails_the_check(tmp_path: Path):
    photos, cloth = a_set(9, 0)
    pick(photos, lambda p: cloth[p.id], tmp_path)
    good = results(simple_method, Marking(0.5, 0.001), tmp_path)
    blind = results(lambda photo: Maps(np.zeros(photo.shape[:2])), Marking(0.5, 0.001), tmp_path)
    assert good["found"] == 6 and blind["found"] == 0
    assert worse("finder", good, blind)
