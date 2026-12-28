from __future__ import annotations

import json

import cv2
import numpy as np
import pytest

torch = pytest.importorskip("torch")
onnx = pytest.importorskip("onnx")

from fabric.comparing import Maps, Marking  # noqa: E402
from fabric.finder import export as finder_export  # noqa: E402
from fabric.finder.crops import CELLS, SIDE, CropMaker, move_fault  # noqa: E402
from fabric.finder.evaluate import check_up, maps_of  # noqa: E402
from fabric.finder.hard_tests import (  # noqa: E402
    names_after_moving,
    names_on_plain_cloth,
    usual_kinds,
)
from fabric.finder.model import FaultFinder, WithProbabilities  # noqa: E402
from fabric.finder.train import Plan, load_finder, losses, to_batch, train  # noqa: E402
from tests.photos import KINDS, a_photo, a_set  # noqa: E402

pytestmark = pytest.mark.train


def maker(moved: float = 0.0) -> CropMaker:
    photos, cloth = a_set()
    return CropMaker(photos, lambda p: cloth[p.id], KINDS, moved=moved)


def test_the_label_lies_on_the_fault():
    """The drawn faults are nearly black, so the labelled cells must be the dark ones."""
    make = maker()
    rng = np.random.default_rng(0)
    for photo, fault in [make.any_fault(rng) for _ in range(8)]:
        example = make.piece(photo, fault, rng)
        full = np.kron(example.cover, np.ones((4, 4))) > 0.99
        dark = example.photo.mean(axis=2) < 40
        assert full.sum() > 100
        assert dark[full].mean() > 0.95


def test_every_fault_counts_the_same_for_its_name():
    example = maker().piece(a_photo(1)[0], a_photo(1)[0].faults[0], np.random.default_rng(1))
    assert example.share.sum() == pytest.approx(1.0, abs=1e-4)
    assert set(np.unique(example.kind[example.share > 0])) == {KINDS.index("Oil Spot")}


def test_a_moved_fault_brings_its_name_but_not_its_cloth():
    make = maker()
    rng = np.random.default_rng(3)
    knot, stained = (a_photo(n)[0] for n in (0, 1))
    base = make.piece(stained, None, rng)
    other = make.piece(knot, knot.faults[0], rng)
    both = move_fault(base, other)
    new = (other.cover > 0.99) & (base.cover == 0)
    assert new.any() and (both.kind[new] == KINDS.index("Knot")).all()
    # Away from the moved fault nothing changes: it is still the other factory's cloth.
    near = cv2.dilate((other.cover > 0).astype(np.uint8), np.ones((9, 9)))
    away = np.kron(near, np.ones((4, 4))) == 0
    assert np.array_equal(both.photo[away], base.photo[away])


def test_examples_are_the_same_for_the_same_numbers():
    first, second = (maker(0.5).make(np.random.default_rng([7, 1])) for _ in range(2))
    assert first.photo.shape == (SIDE, SIDE, 3) and first.cover.shape == (CELLS, CELLS)
    assert np.array_equal(first.photo, second.photo) and np.array_equal(first.cover, second.cover)


def test_an_answer_depends_only_on_its_neighbourhood():
    """The network must not be able to look at the whole photo to recognise the factory."""
    finder = FaultFinder(3, pretrained=False).eval()
    photo = torch.zeros(1, 3, 960, 960, requires_grad=True)
    where, what = finder(photo)
    (where[0, 0, 120, 120] + what[0, :, 120, 120].sum()).backward()
    rows = torch.nonzero(photo.grad.abs().sum((0, 1, 3)))
    assert rows.max() - rows.min() < 480


def test_plain_cloth_teaches_no_names():
    batch = {
        "cover": torch.zeros(1, 4, 4),
        "kind": torch.zeros(1, 4, 4, dtype=torch.long),
        "share": torch.zeros(1, 4, 4),
        "inside": torch.ones(1, 4, 4),
    }
    what = torch.randn(1, 3, 4, 4, requires_grad=True)
    parts = losses(torch.zeros(1, 1, 4, 4), what, batch)
    assert parts["name"].item() == 0


def test_a_stopped_run_ends_like_one_that_was_not_stopped(tmp_path):
    photos, cloth = a_set()
    plan = Plan("a", steps=4, batch=2, check_every=2)
    args = (photos, lambda p: cloth[p.id], KINDS)
    whole = train(plan, *args, tmp_path / "whole", pretrained=False)
    train(plan, *args, tmp_path / "parts", pretrained=False, stop_after=3)  # between two checks
    parts = train(plan, *args, tmp_path / "parts", pretrained=False)
    one, two = (torch.load(p.with_name("last.pt"), weights_only=True) for p in (whole, parts))
    assert one["step"] == two["step"] == 4 and one["history"] == two["history"]
    for name, value in one["finder"].items():
        assert torch.allclose(value, two["finder"][name], atol=1e-6), name


def test_a_run_with_other_settings_is_not_overwritten(tmp_path):
    photos, cloth = a_set(6, 3)
    args = (photos, lambda p: cloth[p.id], KINDS, tmp_path)
    train(Plan("a", steps=1, batch=1), *args, pretrained=False)
    with pytest.raises(ValueError, match="other settings"):
        train(Plan("a", steps=2, batch=1), *args, pretrained=False)


def test_the_saved_finder_gives_the_same_answers(tmp_path):
    photos, cloth = a_set(6, 3)
    file = train(
        Plan("a", steps=1, batch=1),
        photos,
        lambda p: cloth[p.id],
        KINDS,
        tmp_path,
        pretrained=False,
    )
    finder = load_finder(file, len(KINDS))
    maps = maps_of(finder, cloth["p1"])
    assert maps.fault.shape == (480, 640) and maps.full_names().shape == (3, 480, 640)
    assert np.allclose(maps.full_names().sum(axis=0), 1, atol=1e-4)
    batch = torch.from_numpy(cloth["p1"][None])
    fault, names = WithProbabilities(finder)(batch)
    assert np.allclose(fault[0].detach().numpy(), maps.fault, atol=1e-4)
    scores = check_up(finder, photos[:2], lambda p: cloth[p.id], KINDS)
    assert scores["photos"] == 2 and 0.2 <= scores["mark_from"] <= 0.9


def test_a_tiny_difference_after_the_export_is_not_another_mark(tmp_path, monkeypatch):
    photos, cloth = a_set(3, 0)
    finder = FaultFinder(len(KINDS), pretrained=False).eval()

    class AlmostTheSame:
        """Stands in for the exported model, which rounds a little differently."""

        def __init__(self, folder) -> None: ...

        def maps(self, photo: np.ndarray):
            made = maps_of(finder, photo)
            return made.fault + 1e-6, made.full_names()

    monkeypatch.setattr(finder_export, "Inspector", AlmostTheSame)
    (tmp_path / "finder.onnx").write_bytes(b"stands in for the model")
    result = finder_export.check_export(
        finder, tmp_path, photos, lambda p: cloth[p.id], KINDS, Marking(0.001, 0.0001), tmp_path
    )
    assert result["photos_with_other_marks_or_names"] == 0
    saved = json.loads((tmp_path / "export.json").read_text(encoding="utf-8"))
    assert 0 < saved["largest_difference_in_the_fault_map"] < 1e-5  # small, but not hidden


def test_the_finished_model_does_not_name_folders_of_this_computer(tmp_path):
    step = onnx.helper.make_node("Relu", ["photo"], ["fault"])
    step.metadata_props.add(key="pkg.torch.onnx.stack_trace", value="File C:/somebody/model.py")
    shape = [onnx.helper.make_tensor_value_info(n, 1, [2]) for n in ("photo", "fault")]
    graph = onnx.helper.make_graph([step], "finder", shape[:1], shape[1:])
    onnx.save(onnx.helper.make_model(graph), tmp_path / "finder.onnx")
    finder_export.remove_notes(tmp_path / "finder.onnx")
    assert b"somebody" not in (tmp_path / "finder.onnx").read_bytes()
    assert [s.op_type for s in onnx.load(tmp_path / "finder.onnx").graph.node] == ["Relu"]


def test_to_batch_keeps_the_order_of_the_colours():
    example = maker().piece(a_photo(0)[0], None, np.random.default_rng(0))
    example.photo[:] = (10, 20, 30)
    batch = to_batch([example], torch.device("cpu"))
    assert batch["photo"][0, :, 0, 0].tolist() == [10, 20, 30]


def test_names_on_plain_cloth_reveal_who_recognises_the_factory():
    """Two pretended finders: one names every place after the factory, one never does."""
    photos, cloth = a_set(12, 0)
    shape = (3, 120, 160)
    cheat, honest = [], []
    for photo in photos:
        factory = np.full(shape, 0.1, np.float32)
        factory[KINDS.index(photo.kinds[0])] = 0.8
        cheat.append(Maps(np.zeros((480, 640), np.float32), factory, 4))
        same = np.full(shape, 0.1, np.float32)
        same[0] = 0.8
        honest.append(Maps(np.zeros((480, 640), np.float32), same, 4))
    assert names_on_plain_cloth(photos, cheat, KINDS)["named_like_the_hidden_fault"] == 1
    assert names_on_plain_cloth(photos, honest, KINDS)["named_like_the_hidden_fault"] < 0.5


def test_moved_faults_come_from_a_factory_with_other_faults():
    photos, cloth = a_set(12, 0)
    usual = usual_kinds(photos)
    assert usual == {"F1": {"Knot"}, "F2": {"Oil Spot"}, "F3": {"Setup"}}
    finder = FaultFinder(3, pretrained=False)
    result = names_after_moving(finder, photos, lambda p: cloth[p.id], KINDS, usual, count=5)
    assert result["moved_faults"] == 5
    # Every name is one of the three, and never both the fault's and the cloth's.
    assert result["named_like_the_fault"] + result["named_like_the_cloth"] <= 1
