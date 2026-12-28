"""The small TensorFlow model: its answers, its training examples, stopping and shrinking."""

from __future__ import annotations

import _thread
import os
from pathlib import Path

import numpy as np
import pytest

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
keras = pytest.importorskip("keras")
pytest.importorskip("tensorflow")

from fabric.comparing import Maps  # noqa: E402
from fabric.finder.crops import CropMaker  # noqa: E402
from fabric.phone import train as phone_train  # noqa: E402
from fabric.phone.look import PhoneModel, as_maps, squashed  # noqa: E402
from fabric.phone.model import STRIDE, phone_model  # noqa: E402
from fabric.phone.phase4 import choose  # noqa: E402
from fabric.phone.shrink import shrink, unshrunk  # noqa: E402
from fabric.phone.train import CELLS, SIDE, Examples, PhonePlan, load, loss, train  # noqa: E402
from tests.photos import KINDS, a_set  # noqa: E402

pytestmark = pytest.mark.phone


def examples(plan: PhonePlan, helper=None) -> Examples:
    photos, cloth = a_set()
    maker = CropMaker(photos, lambda p: cloth[p.id], KINDS)
    return Examples(maker, plan, len(KINDS), helper)


def dark_places(photo: np.ndarray) -> Maps:
    """Stands in for the finder: the drawn faults are nearly black."""
    fault = (photo.mean(axis=2) < 40).astype(np.float32)
    return Maps(fault, np.full((3, *fault.shape), 1 / 3, np.float32))


def tiny_network(kinds: int, side: int, *, pretrained: bool = True) -> keras.Model:
    """Stands in for the real network where its size doesn't matter: building that takes long."""
    photo = keras.Input((side, side, 3))
    x = keras.layers.Rescaling(1 / 255)(photo)
    x = keras.layers.Conv2D(8, STRIDE, strides=STRIDE, activation="relu")(x)
    x = keras.layers.BatchNormalization()(x)
    where = keras.layers.Conv2D(1, 1, activation="sigmoid")(x)
    what = keras.layers.Softmax()(keras.layers.Conv2D(kinds, 1)(x))
    return keras.Model(photo, keras.layers.Concatenate()([where, what]))


def test_the_answer_is_a_certainty_and_one_share_per_kind():
    model = phone_model(3, 64, pretrained=False)
    answer = np.asarray(model(np.zeros((1, 64, 64, 3), np.float32)))
    assert answer.shape == (1, 16, 16, 4)
    assert np.allclose(answer[..., 1:].sum(-1), 1, atol=1e-5)
    assert answer[..., 0].max() < 0.2  # it starts with "probably no fault"
    maps = as_maps(answer[0])
    assert maps.fault.shape == (16, 16) and maps.names.shape == (3, 16, 16)


def test_the_label_still_lies_on_the_fault_after_squeezing():
    """The drawn faults are nearly black, so the labelled cells must be the dark ones."""
    data = examples(PhonePlan("a", helped=False))
    rng = np.random.default_rng(5)
    labelled = 0
    for photo, fault in [data.maker.any_fault(rng) for _ in range(12)]:
        view, maps = data.one(data.maker.piece(photo, fault, rng), rng)
        assert view.shape == (SIDE, SIDE, 3) and maps.shape == (CELLS, CELLS, 3 + 3 + 1 + 3)
        full = np.kron(maps[..., 1], np.ones((4, 4))) > 0.99
        labelled += full.sum()
        assert not full.any() or (view.mean(axis=2) < 40)[full].mean() > 0.95
    assert labelled > 10_000


def test_both_versions_learn_from_the_same_pictures():
    alone = examples(PhonePlan("a", helped=False, batch=2, steps=2))[1]
    helped = examples(PhonePlan("b", helped=True, batch=2, steps=2), dark_places)[1]
    assert np.array_equal(alone[0], helped[0])
    assert np.array_equal(alone[1][..., :6], helped[1][..., :6])  # the labels
    assert not alone[1][..., 6:].any() and helped[1][..., 7:].any()  # the finder's answers


def test_a_right_answer_costs_less_than_a_wrong_one():
    plan = PhonePlan("a", helped=True, batch=4, steps=1)
    _, truth = examples(plan, dark_places)[0]
    fault, kind = truth[..., 1:2], truth[..., 3:6]
    right = np.concatenate([fault, kind], axis=-1).astype(np.float32)
    wrong = np.concatenate([1 - fault, np.roll(kind, 1, axis=-1)], axis=-1).astype(np.float32)
    for helped in (False, True):
        cost = loss(helped, 3)
        assert float(cost(truth, right)) < 0.5 * float(cost(truth, wrong))


def test_a_stopped_run_ends_like_one_without_a_break(tmp_path: Path, monkeypatch):
    """Ctrl+C in the second round: the same command goes on, and nothing is lost."""
    photos, cloth = a_set(6, 3)
    plan = PhonePlan("a", helped=False, rounds=2, steps=3, batch=2)
    presses: list = []
    make = Examples.__getitem__

    def watched(self, index: int):
        if self.round == 1 and presses:
            presses.pop()()
        return make(self, index)

    def go(folder: str) -> Path:
        pixels = lambda p: cloth[p.id]  # noqa: E731
        return train(plan, photos, pixels, KINDS, None, tmp_path / folder, pretrained=False)

    monkeypatch.setattr(phone_train, "phone_model", tiny_network)
    monkeypatch.setattr(phone_train.Examples, "__getitem__", watched)
    whole = load(go("whole"), 3, 96).get_weights()
    presses.append(_thread.interrupt_main)  # what Ctrl+C does
    with pytest.raises(KeyboardInterrupt):
        go("parts")
    assert not presses
    parts = load(go("parts"), 3, 96).get_weights()
    assert all(np.allclose(a, b, atol=1e-4) for a, b in zip(whole, parts, strict=True))


def test_shrinking_keeps_the_answers(tmp_path: Path):
    _, cloth = a_set(6, 0)
    model = phone_model(3, 96, pretrained=False)
    small = shrink(model, cloth.values(), tmp_path / "small.tflite")
    large = unshrunk(model, tmp_path / "large.tflite")
    # Not a quarter: a network this small also carries a step size for each of its channels.
    assert small.stat().st_size < 0.6 * large.stat().st_size
    for photo in list(cloth.values())[:3]:
        exact = as_maps(np.asarray(model(squashed(photo, 96)[None].astype(np.float32)))[0])
        for file, close in ((large, 1e-4), (small, 0.1)):
            maps = PhoneModel(file).maps(photo)
            assert np.abs(maps.fault - exact.fault).max() < close
            assert np.abs(maps.names - exact.names).max() < close


def test_the_browser_gets_a_model_for_exactly_one_photo(tmp_path: Path):
    """The browser's runtime refuses "any number of photos" (-1); Python's runtime doesn't mind."""
    model = tiny_network(3, 64)
    small = shrink(model, [np.zeros((64, 64, 3), np.uint8)], tmp_path / "small.tflite")
    for file in (small, unshrunk(model, tmp_path / "whole.tflite")):
        runtime = PhoneModel(file)
        for side in (runtime.input, runtime.output):
            assert side["shape_signature"][0] == 1


def test_the_fastest_version_that_is_close_enough_is_chosen():
    rows = {
        "slow": {"balance": 0.70, "milliseconds": 90},
        "fast": {"balance": 0.69, "milliseconds": 40},
        "too weak": {"balance": 0.60, "milliseconds": 10},
    }
    assert choose(rows) == "fast"
