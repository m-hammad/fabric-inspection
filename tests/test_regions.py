from __future__ import annotations

import numpy as np

from fabric.regions import Region, find_regions


def a_map(*boxes: tuple[int, int, int, int], value: float = 0.9) -> np.ndarray:
    fault_map = np.full((200, 300), 0.05, np.float32)
    for top, bottom, left, right in boxes:
        fault_map[top:bottom, left:right] = value
    return fault_map


def test_marks_each_place_once_largest_first():
    regions = find_regions(a_map((20, 60, 20, 60), (120, 180, 200, 280)), 0.5)
    assert [int(r.mask.sum()) for r in regions] == [60 * 80, 40 * 40]
    assert all(abs(r.certainty - 0.9) < 0.01 for r in regions)


def test_nothing_to_mark():
    assert find_regions(a_map(), 0.5) == []


def test_specks_are_ignored():
    assert find_regions(a_map((10, 12, 10, 12)), 0.5) == []


def test_a_broken_line_is_one_fault():
    line = a_map((100, 104, 20, 140), (100, 104, 142, 280))
    assert len(find_regions(line, 0.5)) == 1


def test_names_are_averaged_inside_the_place():
    names = np.zeros((2, 200, 300), np.float32)
    names[0], names[1] = 0.3, 0.7
    names[:, :100] = [[[1.0]], [[0.0]]]  # another answer elsewhere must not count
    region = find_regions(
        a_map((120, 180, 200, 280)), 0.5, name_maps=names, names=("Hole", "Slub")
    )[0]
    assert region.name == "Slub"
    assert abs(region.name_certainty - 0.7) < 1e-5


def test_outline_is_in_shares_of_the_photo():
    outline = np.array(find_regions(a_map((50, 100, 150, 300)), 0.5)[0].outline())
    assert abs(outline[:, 0].min() - 0.5) < 0.01 and abs(outline[:, 0].max() - 1.0) < 0.01
    assert abs(outline[:, 1].min() - 0.25) < 0.01 and abs(outline[:, 1].max() - 0.5) < 0.01


def test_a_mark_knows_its_place_on_the_photo():
    mask = a_map((50, 60, 150, 170), (55, 80, 160, 165)) > 0.5
    region = Region.of(mask, 0.9)
    assert np.array_equal(region.mask, mask) and region.size == mask.sum()
    assert region.part.shape == (30, 20)  # only its own box is kept
    beside = np.zeros_like(mask)
    beside[:, :155] = True
    assert region.shared_with(beside) == (mask & beside).sum() == 50
