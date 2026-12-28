"""Looks at one photo with the finished model. The app uses this, and it needs no PyTorch.

models/finder.onnx is the network, models/finder.json the limits that were chosen for it on the
validation photos (see reports/phase3/).
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort

from fabric.pixels import pad, resize
from fabric.regions import Region, find_regions


@dataclass(frozen=True)
class Limits:
    version: str
    names: tuple[str, ...]
    longer_side: int  # photos are scaled to this size first
    mark_from: float  # a place is marked when the map reaches this value
    name_from: float  # a name is suggested when its certainty reaches this value
    min_area: float  # smaller marks (as a share of the photo) are ignored

    @classmethod
    def load(cls, path: Path) -> Limits:
        values = json.loads(path.read_text(encoding="utf-8"))
        return cls(**{**values, "names": tuple(values["names"])})

    def save(self, path: Path) -> None:
        path.write_bytes((json.dumps(asdict(self), indent=2) + "\n").encode())


@dataclass(frozen=True)
class Look:
    regions: list[Region]
    marks: list[dict[str, Any]]  # the same places, ready for the database and the page
    seconds: float


class Inspector:
    def __init__(self, folder: Path, threads: int = 2) -> None:
        self.limits = Limits.load(folder / "finder.json")
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        self.session = ort.InferenceSession(
            str(folder / "finder.onnx"), options, providers=["CPUExecutionProvider"]
        )

    def maps(self, photo: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Two maps the size of the scaled photo: how likely a fault is, and each name."""
        small = resize(photo, self.limits.longer_side)
        height, width = small.shape[:2]
        batch = pad(small, 32)[None].astype(np.uint8)
        fault, names = self.session.run(None, {"photo": batch})
        return fault[0, :height, :width], names[0, :, :height, :width]

    def look(self, photo: np.ndarray) -> Look:
        start = time.perf_counter()
        fault, names = self.maps(photo)
        regions = find_regions(
            fault,
            self.limits.mark_from,
            min_area=self.limits.min_area,
            name_maps=names,
            names=self.limits.names,
        )
        marks = [as_mark(region, self.limits) for region in regions]
        return Look(regions, marks, time.perf_counter() - start)


def as_mark(region: Region, limits: Limits) -> dict[str, Any]:
    return {
        "outline": region.outline(),
        "certainty": round(region.certainty, 3),
        "name": region.name,
        "name_certainty": round(region.name_certainty, 3),
        # Below the limit the app shows no name: a person has to say what it is.
        "sure": region.name_certainty >= limits.name_from,
    }
