from __future__ import annotations

from pathlib import Path

import numpy as np

from fabric.config import Settings
from fabric.own_photos import make_folders, run
from fabric.pixels import read_photo, save_jpeg
from tests.cloth import plain, with_stain
from tests.conftest import DarkSpots


def test_every_photo_is_scored_by_its_folder(tmp_path: Path):
    folder, out = tmp_path / "own", tmp_path / "reports"
    assert make_folders(folder) is True  # empty folders: nothing to score yet
    save_jpeg(with_stain(plain(seed=1)), folder / "Oil spot" / "right.jpg")
    save_jpeg(with_stain(plain(seed=2)), folder / "Hole" / "wrong name.jpg")
    save_jpeg(plain(seed=3), folder / "Slub" / "missed.jpg")
    save_jpeg(plain(seed=4), folder / "No fault" / "fine.jpg")
    save_jpeg(plain(seed=5) // 8, folder / "Knot" / "dark.jpg")
    (folder / "Knot" / "phone.heic").write_bytes(b"not readable here")
    assert make_folders(folder) is False

    result = run(folder, DarkSpots(), Settings(_env_file=None), out)
    assert (result["photos"], result["refused"], result["unreadable"]) == (4, 1, 1)
    assert result["faults_marked"]["right"] == 2 / 3
    assert result["shown_names_right"]["right"] == 1 / 2
    assert result["plain_cloth_left_alone"]["right"] == 1
    assert result["by_kind"]["Slub"] == {"photos": 1, "marked": 0}
    assert "4 photos" in (out / "own_photos.md").read_text(encoding="utf-8")
    assert "right.jpg" not in (out / "own_photos.json").read_text(encoding="utf-8")
    overview = read_photo(folder / "marked.jpg")
    assert overview.shape == (360, 1600, 3) and np.ptp(overview) > 200


def test_without_a_sure_name_nothing_is_said_about_names(tmp_path: Path):
    make_folders(tmp_path)
    save_jpeg(with_stain(plain()), tmp_path / "Oil spot" / "a.jpg")
    unsure = DarkSpots(certainty=0.55)  # below its limit for showing a name
    result = run(tmp_path, unsure, Settings(_env_file=None), tmp_path / "reports")
    assert result["faults_marked"]["right"] == 1 and result["shown_names_right"] is None
