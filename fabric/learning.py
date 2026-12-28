"""Turns people's corrections into new training examples.

The examples are written in the layout of the main photo set (photos, outlines, a table), so the
same reader checks them and the same training can use them (`fabric train-finder
--with-corrections`).
What each correction teaches:

- another name: the places the model marked, with the name a person gave them;
- no fault after all: plain cloth that looked like a fault to the model;
- a missed fault: the box a person drew, with its name.
"""

from __future__ import annotations

import csv
import shutil
from collections.abc import Sequence
from pathlib import Path

import yaml
from sqlalchemy import select
from sqlalchemy.orm import Session

from fabric.erp.schema import Correction, Inspection
from fabric.faults import fault_kinds

FACTORY = "app"  # photos from the app count as one more factory
COLUMNS = (
    *("filename", "split", "device", "factory_id", "width", "height"),
    *("classes", "n_instances", "group_id"),
)
Outline = Sequence[Sequence[float]]


def faults_after(corrections: Sequence[Correction]) -> list[tuple[str, Outline]]:
    """The faults on one photo, as people see them. None means: this is plain cloth."""
    faults: list[tuple[str, Outline]] = []
    for each in corrections:
        if each.what == "name":  # an entry covers every mark on its photo, and so does its name
            faults = [(each.new, mark["outline"]) for mark in each.inspection.marks]
        elif each.what == "missed fault":
            faults.append((each.new, each.outline))
    return faults


def write_examples(session: Session, uploads: Path, out: Path) -> dict[str, int]:
    """Writes all corrected photos. Running it again only adds what is new."""
    by_photo: dict[Inspection, list[Correction]] = {}
    for each in session.scalars(select(Correction).order_by(Correction.id)).unique():
        by_photo.setdefault(each.inspection, []).append(each)

    for split in ("train", "valid", "test"):  # the reader expects all three; only one is used
        (out / split / "images").mkdir(parents=True, exist_ok=True)
        (out / split / "labels_seg").mkdir(parents=True, exist_ok=True)
    names = list(fault_kinds())
    (out / "data.yaml").write_bytes(yaml.safe_dump({"names": names}).encode())
    count = {"photos": 0, "with a fault": 0, "plain cloth": 0}
    with (out / "dataset_metadata.csv").open("w", encoding="utf-8", newline="") as file:
        table = csv.writer(file, lineterminator="\n")
        table.writerow(COLUMNS)
        for photo, corrections in by_photo.items():
            faults = faults_after(corrections)
            shutil.copyfile(uploads / photo.photo, out / "train" / "images" / photo.photo)
            lines = [
                " ".join([str(names.index(kind)), *(f"{v:.5f}" for xy in outline for v in xy)])
                for kind, outline in faults
            ]
            label_file = out / "train" / "labels_seg" / f"{Path(photo.photo).stem}.txt"
            label_file.write_bytes("".join(f"{line}\n" for line in lines).encode())
            kinds = ";".join(sorted({kind for kind, _ in faults}))
            place = f"{photo.lot.number} roll {photo.roll} metre {photo.metre}"
            table.writerow(
                [photo.photo, "train", photo.source, FACTORY, photo.width, photo.height]
                + [kinds, len(faults), place]
            )
            count["photos"] += 1
            count["with a fault" if faults else "plain cloth"] += 1
    return count
