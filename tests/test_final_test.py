from __future__ import annotations

import json

import numpy as np
import pytest

from fabric.comparing import Maps, Marking, simple_method
from fabric.final_test import AlreadyUsed, run
from tests.photos import KINDS, a_set


def always_unsure(photo: np.ndarray) -> Maps:
    """Finds the dark stains and calls every one of them a knot, with 40% certainty."""
    dark = (photo.mean(axis=2) < 30).astype(np.float32)
    names = np.full((3, *dark.shape), 0.3, np.float32)
    names[0] = 0.4
    return Maps(dark, names)


def test_the_test_photos_can_be_used_only_once(tmp_path):
    photos, cloth = a_set(9, 0)
    methods = {
        "simple method": (simple_method, Marking(0.6, 0.0004), 1.0),
        "finder": (always_unsure, Marking(0.5, 0.0004), 0.5),
    }
    args = (methods, photos, photos[:3], lambda p: cloth[p.id], lambda p: cloth[p.id], KINDS)
    result = run(*args, tmp_path)
    assert result["ours"]["finder"]["found"] == 1
    assert result["ours"]["finder"]["named_right"] == pytest.approx(1 / 3)
    assert result["ours"]["finder"]["names_shown"] == 0  # 40% isn't sure enough
    assert result["ours"]["simple method"]["named_right"] is None
    saved = json.loads((tmp_path / "final_test.json").read_text())
    assert saved["photos"] == {"ours": 9, "second_set": 3}
    assert "9 test photos" in (tmp_path / "final_test.md").read_text()
    with pytest.raises(AlreadyUsed):
        run(*args, tmp_path)
