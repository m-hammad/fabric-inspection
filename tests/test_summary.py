"""Every number in the documents comes from a file under reports/."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from fabric import summary
from fabric.summary import FINDER, PHONE, filled, write

TEXT = "# Title\n\n<!-- results:own -->\nold\n<!-- /results -->\n\nEnd.\n"
OWN = {
    "photos": 50,
    "faults_marked": {"right": 0.84, "low": 0.7, "high": 0.95, "photos": 40},
    "plain_cloth_left_alone": None,
    "shown_names_right": {"right": 0.5, "low": 0.3, "high": 0.7, "photos": 20},
}


def save(file: Path, report: dict) -> None:
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(json.dumps(report), encoding="utf-8")


def test_a_block_is_filled_and_filling_it_again_changes_nothing(tmp_path: Path):
    save(tmp_path / "phase6" / "own_photos.json", OWN)
    once = filled(TEXT, tmp_path)
    assert "84%" in once and "70% to 95%" in once and "old" not in once
    assert once.startswith("# Title") and once.endswith("End.\n")
    assert "Plain cloth" not in once  # nothing to say about photos that weren't taken
    assert filled(once, tmp_path) == once


def test_the_text_between_two_empty_blocks_stays(tmp_path: Path):
    empty = "<!-- results:own -->\n<!-- /results -->\n"
    text = filled(f"{empty}\nBetween.\n\n{empty}\nEnd.\n", tmp_path)
    assert text.count("Not measured yet") == 2
    assert "\nBetween.\n" in text and text.endswith("\nEnd.\n")
    assert filled(text, tmp_path) == text


def test_what_is_not_measured_yet_is_said(tmp_path: Path):
    assert "Not measured yet: `uv run fabric own-photos`" in filled(TEXT, tmp_path)


def test_an_unknown_block_is_an_error(tmp_path: Path):
    with pytest.raises(KeyError):
        filled(TEXT.replace("results:own", "results:nonsense"), tmp_path)


def test_the_check_notices_old_numbers_without_changing_them(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(summary, "PROJECT_ROOT", tmp_path)
    (tmp_path / "docs").mkdir()
    for name in ("README.md", "docs/MODEL_CARD.md"):
        (tmp_path / name).write_bytes(TEXT.encode())
    reports = tmp_path / "reports"
    save(reports / "phase6" / "own_photos.json", OWN)
    documents = ["README.md", "docs/MODEL_CARD.md", "reports/summary.json"]
    assert write(reports, check=True) == documents
    assert (tmp_path / "README.md").read_bytes() == TEXT.encode()
    assert write(reports, check=False) == documents
    assert write(reports, check=True) == []
    # Links lead to the reports from the folder the document is in.
    assert "](reports/phase6/" in (tmp_path / "README.md").read_text(encoding="utf-8")
    assert "](../reports/phase6/" in (tmp_path / "docs/MODEL_CARD.md").read_text(encoding="utf-8")
    save(reports / "phase6" / "own_photos.json", {**OWN, "photos": 51})
    assert write(reports, check=True) == documents[:2]


def scores(found: float) -> dict:
    row = {"found": found, "found_at_half": found / 2, "marks_right": 0.5}
    row |= {"quiet_when_clean": 0.2, "named_right": 0.9}
    row |= {f"{name}_margin": [0.1, 0.9] for name in list(row)}
    by_kind = {"Hole": {"faults": 3, "found": found, "named_right": None}}
    return row | {
        "false_alarms_per_photo": 1.2,
        "names_shown": 0.8,
        "shown_names_right": 0.95,
        "by_kind": by_kind,
    }


def test_the_page_about_the_model_gets_its_numbers(tmp_path: Path):
    methods = {"simple method": scores(0.4), FINDER: scores(0.8), PHONE: scores(0.7)}
    test = {"photos": {"ours": 142, "second_set": 1139}, "ours": methods, "second_set": methods}
    save(tmp_path / "phase3" / "final_test.json", test)
    page = summary.for_the_page(tmp_path)
    assert page["ours"]["found"] == 0.8 and page["simple"]["found"] == 0.4
    assert page["photos"]["ours"] == 142 and page["by_kind"]["Hole"]["faults"] == 3
    assert "80%" in summary.final(test) and "Hole" in summary.kinds(test)
    assert f"| {FINDER}, second set | 80% | 95% |" in summary.names(test)


def test_kinds_that_were_in_no_training_photo_are_shown_as_unknown():
    kinds = {
        "Hole": {"faults": 3, "found": 0.7, "named_right": 0.3},
        "(needle mark)": {"faults": 5, "found": 0.1, "named_right": 0.0},
    }
    row = scores(0.4) | {"by_kind": kinds}
    text = summary.second({"second_set": {FINDER: row, PHONE: row}})
    assert "| Needle mark | no | 5 | 10% | 10% |\n| Hole | yes | 3 | 70% | 70% |" in text


def test_a_method_that_marks_nothing_can_be_shown():
    silent = scores(0.0) | {"marks_right": None, "named_right": None}
    del silent["marks_right_margin"], silent["named_right_margin"]
    methods = {"simple method": silent, FINDER: scores(0.8), PHONE: silent}
    test = {"photos": {"ours": 142, "second_set": 1139}, "ours": methods, "second_set": methods}
    assert "| - |" in summary.final(test)
