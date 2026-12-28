from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pytest

from fabric.data.photos import PhotoSetProblem, load_bdfd9, load_fabrid, read_outlines
from fabric.faults import fault_kinds
from fabric.pixels import save_jpeg
from tests.cloth import plain

BOX = "0.1 0.1 0.3 0.1 0.3 0.2 0.1 0.2"


@pytest.fixture
def small_set(tmp_path: Path) -> Path:
    """Two photos in the layout of BDFD9."""
    names = "\n".join(f"  {i}: {name}" for i, name in enumerate(fault_kinds()))
    (tmp_path / "data.yaml").write_text(f"names:\n{names}\n")
    rows = []
    for name, split, line in (("a", "train", f"4 {BOX}"), ("b", "test", "")):
        for folder in ("images", "labels_seg"):
            for each in ("train", "valid", "test"):
                (tmp_path / each / folder).mkdir(parents=True, exist_ok=True)
        save_jpeg(plain(), tmp_path / split / "images" / f"{name}.jpg")
        (tmp_path / split / "labels_seg" / f"{name}.txt").write_text(line)
        kinds = "Oil Spot" if line else ""
        rows.append([f"{name}.jpg", split, "Phone", "F1", 320, 240, kinds, int(bool(line)), "g1"])
    with (tmp_path / "dataset_metadata.csv").open("w", newline="") as file:
        head = "filename split device factory_id width height classes n_instances group_id"
        csv.writer(file).writerows([head.split(), *rows])
    return tmp_path


def test_reads_photos_with_their_faults(small_set: Path):
    first, second = load_bdfd9(small_set)
    assert (first.id, first.split, first.factory, first.kinds) == (
        "a",
        "train",
        "F1",
        ("Oil Spot",),
    )
    assert first.faults[0].area == pytest.approx(0.02) and not first.faults[0].drawn
    assert second.faults == () and second.split == "test"


def test_a_missing_photo_stops_the_reading(small_set: Path):
    (small_set / "train/images/a.jpg").rename(small_set / "train/images/z.jpg")
    with pytest.raises(PhotoSetProblem, match="a.jpg: the photo or its label file is missing"):
        load_bdfd9(small_set)


def test_a_photo_that_is_not_in_the_table_stops_the_reading(small_set: Path):
    save_jpeg(plain(), small_set / "train/images/extra.jpg")
    with pytest.raises(PhotoSetProblem, match="3 photos on disk, but 2 in the table"):
        load_bdfd9(small_set)


@pytest.mark.parametrize(
    ("line", "reason"),
    [
        (f"9 {BOX}", "unknown fault number 9"),
        ("4 0.1 0.1 1.3 0.1 1.3 0.2", "leaves the photo"),
        ("4 0.1 0.1 0.3", "not a list of corners"),
        ("4 0.1 0.1 0.3 0.3", "at least three corners"),
        (f"3 {BOX}", "name different faults"),
        ("", "0 outlines, the table says 1"),
    ],
)
def test_a_wrong_label_stops_the_reading(small_set: Path, line: str, reason: str):
    (small_set / "train/labels_seg/a.txt").write_text(line)
    with pytest.raises(PhotoSetProblem, match=reason):
        load_bdfd9(small_set)


def test_every_problem_is_listed_not_only_the_first(small_set: Path):
    (small_set / "train/labels_seg/a.txt").write_text(f"9 {BOX}\n4 2 2 3 3 4 4")
    with pytest.raises(PhotoSetProblem) as caught:
        load_bdfd9(small_set)
    assert len(caught.value.problems) >= 2


def test_a_real_outline_is_told_apart_from_a_rectangle(tmp_path: Path):
    file = tmp_path / "x.txt"
    file.write_text(f"0 {BOX}\n0 0.1 0.1 0.3 0.12 0.28 0.2 0.12 0.2")
    problems: list[str] = []
    assert [f.drawn for f in read_outlines(file, ["Hole"], problems)] == [False, True]
    assert problems == []


def test_reads_the_second_photo_set(tmp_path: Path):
    for folder in ("labelled/images", "labelled/labels", "clean"):
        (tmp_path / folder).mkdir(parents=True)
    names = "['Needle Mark Defect', 'hole Defect', 'missing yarn Defect', 'stain Defect']"
    (tmp_path / "labelled/data.yaml").write_text(f"names: {names}\n")
    for name, line in (("IMG_1", f"3 {BOX}"), ("F001_clean_1", "")):
        save_jpeg(plain(), tmp_path / f"labelled/images/{name}.jpg")
        (tmp_path / f"labelled/labels/{name}.txt").write_text(line)
    save_jpeg(plain(), tmp_path / "clean/F001_clean_close2.jpg")
    stained, clean = load_fabrid(tmp_path)
    assert stained.kinds == ("Oil Spot",) and np.allclose(stained.faults[0].outline[0], 0.1)
    assert clean.faults == () and clean.group == "F001_clean"
