from __future__ import annotations

from decimal import Decimal

import numpy as np
import pytest

from fabric.data.photos import load_bdfd9
from fabric.erp import service
from fabric.erp.service import Place
from fabric.learning import write_examples
from fabric.pixels import save_jpeg
from tests.cloth import plain, with_stain
from tests.conftest import DarkSpots

pytestmark = pytest.mark.db
BY = "Sana, inspection"
BOX = [[0.1, 0.1], [0.3, 0.1], [0.3, 0.2], [0.1, 0.2]]


@pytest.fixture
def inspect(session, lot, tmp_path):
    """Records a photo as the app does and returns the inspection."""

    def run(name: str, cloth: np.ndarray):
        save_jpeg(cloth, tmp_path / "uploads" / name)
        place = Place(lot.id, 1, Decimal(3))
        size = (cloth.shape[1], cloth.shape[0])
        look = DarkSpots().look(cloth)
        return service.record(
            session, place, look, photo=name, size=size, model="test-1", inspector=BY
        )

    return run


def test_every_correction_becomes_an_example(session, inspect, tmp_path):
    renamed = inspect("renamed.jpg", with_stain(plain()))
    service.approve(session, renamed.entry.id, kind="Hole", work="cut out", by=BY)
    wrong = inspect("wrong.jpg", with_stain(plain()))
    service.reject(session, wrong.entry.id, by=BY)
    missed = inspect("missed.jpg", plain())
    service.add_missed(session, missed.id, kind="Slub", outline=BOX, by=BY)
    elsewhere = inspect("elsewhere.jpg", with_stain(plain()))
    service.reject(session, elsewhere.entry.id, by=BY)
    service.add_missed(session, elsewhere.id, kind="Knot", outline=BOX, by=BY)
    agreed = inspect("agreed.jpg", with_stain(plain()))
    service.approve(session, agreed.entry.id, kind="Oil Spot", work="clean", by=BY)

    out = tmp_path / "corrections"
    for _ in range(2):  # running it twice changes nothing
        count = write_examples(session, tmp_path / "uploads", out)
        assert count == {"photos": 4, "with a fault": 3, "plain cloth": 1}
        examples = {p.id: p for p in load_bdfd9(out)}  # the reader of the photo set accepts them
        assert {name: p.kinds for name, p in examples.items()} == {
            "renamed": ("Hole",),
            "wrong": (),
            "missed": ("Slub",),
            "elsewhere": ("Knot",),
        }
    assert np.allclose(examples["missed"].faults[0].outline, BOX)
    assert np.allclose(examples["renamed"].faults[0].outline, renamed.marks[0]["outline"])
    assert all(p.split == "train" and p.factory == "app" for p in examples.values())


def test_without_corrections_there_is_nothing_to_learn(session, inspect, tmp_path):
    inspect("a.jpg", plain())
    count = write_examples(session, tmp_path / "uploads", tmp_path / "corrections")
    assert count["photos"] == 0 and load_bdfd9(tmp_path / "corrections") == []
