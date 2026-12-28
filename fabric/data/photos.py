"""Reads both photo sets into one list, and stops when something doesn't fit.

A quiet mistake here (a label file that belongs to another photo, a class number that means
something else) would spoil every result after it. So nothing is skipped: each problem is
collected, and the reading fails with the full list.
"""

from __future__ import annotations

import csv
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

from fabric.faults import fault_kinds

SPLITS = {"train": "train", "valid": "validation", "test": "test"}
SLACK = 0.002  # an outline may lie this far outside the photo (rounding); it is then cut off


class PhotoSetProblem(RuntimeError):
    """The photos and their labels don't fit together."""

    def __init__(self, problems: Sequence[str]) -> None:
        shown = "\n".join(f"  - {p}" for p in problems[:20])
        more = f"\n  ... and {len(problems) - 20} more" if len(problems) > 20 else ""
        super().__init__(f"{len(problems)} problem(s) in the photo set:\n{shown}{more}")
        self.problems = list(problems)


@dataclass(frozen=True)
class Fault:
    kind: str
    outline: np.ndarray  # x and y of each corner, as shares of the photo's width and height
    drawn: bool  # False: the label is only a rectangle around the fault

    @property
    def area(self) -> float:
        """Share of the photo."""
        x, y = self.outline.T
        return float(abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1))) / 2)


@dataclass(frozen=True)
class Photo:
    id: str
    path: Path
    split: str  # train, validation or test
    factory: str
    phone: str
    group: str  # near-identical photos share a group
    width: int
    height: int
    faults: tuple[Fault, ...]

    @property
    def kinds(self) -> tuple[str, ...]:
        return tuple(sorted({f.kind for f in self.faults}))


def read_outlines(path: Path, names: Sequence[str], problems: list[str]) -> tuple[Fault, ...]:
    """One line per fault: the number of the kind, then x and y of each corner (YOLO format)."""
    faults = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        where = f"{path.name} line {number}"
        try:
            kind, *values = (float(v) for v in line.split())
            outline = np.array(values, np.float64).reshape(-1, 2)
        except ValueError:
            problems.append(f"{where}: not a list of corners")
            continue
        if kind != int(kind) or not 0 <= kind < len(names):
            problems.append(f"{where}: unknown fault number {kind:g}")
        elif len(outline) < 3:
            problems.append(f"{where}: an outline needs at least three corners")
        elif outline.min() < -SLACK or outline.max() > 1 + SLACK:
            problems.append(f"{where}: the outline leaves the photo")
        else:
            faults.append(Fault(names[int(kind)], outline.clip(0, 1), not is_rectangle(outline)))
    return tuple(faults)


def is_rectangle(outline: np.ndarray) -> bool:
    """Four corners that only use two x and two y values: a box somebody dragged."""
    return len(outline) == 4 and all(len(set(np.round(v, 5))) == 2 for v in outline.T)


def load_bdfd9(photos: Path) -> list[Photo]:
    root = next((p.parent for p in photos.rglob("dataset_metadata.csv")), None)
    if root is None:
        raise PhotoSetProblem([f"no dataset_metadata.csv in {photos}: run `fabric download`"])
    names = read_names(root / "data.yaml")
    if names != list(fault_kinds()):
        raise PhotoSetProblem([f"the photo set's faults {names} differ from config/faults.yaml"])
    problems: list[str] = []
    found = []
    with (root / "dataset_metadata.csv").open(encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            name, split = row["filename"], row["split"]
            path = root / split / "images" / name
            labels = root / split / "labels_seg" / f"{Path(name).stem}.txt"
            if split not in SPLITS or not path.is_file() or not labels.is_file():
                problems.append(f"{name}: the photo or its label file is missing")
                continue
            faults = read_outlines(labels, names, problems)
            size = image_size(path)
            if size != (int(row["width"]), int(row["height"])):
                problems.append(f"{name}: is {size}, but the table says something else")
            if len(faults) != int(row["n_instances"]):
                problems.append(
                    f"{name}: {len(faults)} outlines, the table says {row['n_instances']}"
                )
            if {f.kind for f in faults} != set(filter(None, row["classes"].split(";"))):
                problems.append(f"{name}: the outlines and the table name different faults")
            found.append(
                Photo(
                    id=Path(name).stem,
                    path=path,
                    split=SPLITS[split],
                    factory=row["factory_id"],
                    phone=row["device"],
                    group=row["group_id"],
                    width=size[0],
                    height=size[1],
                    faults=faults,
                )
            )
    on_disk = sum(1 for split in SPLITS for _ in (root / split / "images").iterdir())
    if on_disk != len(found):
        problems.append(f"{on_disk} photos on disk, but {len(found)} in the table")
    if problems:
        raise PhotoSetProblem(problems)
    return found


# FabriD's own names for its faults. Two of them are the same thing as a kind this project knows;
# the other two are new to every model here, so only finding them counts, not naming them.
FABRID_KINDS = {
    "hole Defect": "Hole",
    "stain Defect": "Oil Spot",
    "Needle Mark Defect": "(needle mark)",
    "missing yarn Defect": "(missing yarn)",
}


def load_fabrid(photos: Path) -> list[Photo]:
    """The labelled photos with a fault, and all photos without one. Only ever used for testing."""
    labelled, clean = photos / "labelled", photos / "clean"
    if not labelled.is_dir() or not clean.is_dir():
        raise PhotoSetProblem([f"no photos in {photos}: run `fabric download`"])
    names = read_names(labelled / "data.yaml")
    if set(names) != set(FABRID_KINDS):
        raise PhotoSetProblem([f"FabriD's faults are {names}, expected {list(FABRID_KINDS)}"])
    problems: list[str] = []
    found = []
    for path in sorted((labelled / "images").iterdir()):
        labels = labelled / "labels" / f"{path.stem}.txt"
        if not labels.is_file():
            problems.append(f"{path.name}: its label file is missing")
            continue
        faults = read_outlines(labels, [FABRID_KINDS[n] for n in names], problems)
        if faults:  # the ones without a fault are copies of photos in the other folder
            found.append(elsewhere(path, faults))
    found += [elsewhere(path, ()) for path in sorted(clean.iterdir())]
    if problems:
        raise PhotoSetProblem(problems)
    return found


def elsewhere(path: Path, faults: tuple[Fault, ...]) -> Photo:
    with Image.open(path) as image:
        width, height = image.size
        if image.getexif().get(274, 1) >= 5:  # stored lying on its side
            width, height = height, width
    # Photos of the same piece of cloth are named F001_clean_close2, F001_clean_close3, ...
    group = "_".join(path.stem.split("_")[:2]) if path.stem.startswith("F") else path.stem
    return Photo(path.stem, path, "test", "elsewhere", "unknown", group, width, height, faults)


def read_names(path: Path) -> list[str]:
    names = yaml.safe_load(path.read_text(encoding="utf-8"))["names"]
    return list(names.values()) if isinstance(names, dict) else list(names)


def image_size(path: Path) -> tuple[int, int]:
    """Width and height. A photo that is stored turned would not match its outlines."""
    with Image.open(path) as image:
        if image.getexif().get(274, 1) != 1:
            raise PhotoSetProblem([f"{path.name} is stored turned: its outlines wouldn't fit"])
        return image.size


def of_split(photos: Iterable[Photo], split: str) -> list[Photo]:
    return [p for p in photos if p.split == split]
