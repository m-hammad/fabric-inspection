"""Turns the chosen PyTorch finder into models/finder.onnx, which the app runs without PyTorch."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import torch

from fabric.comparing import Maps, Marking, Pixels, score_all
from fabric.data.photos import Photo
from fabric.finder.evaluate import maps_of
from fabric.finder.model import FaultFinder, WithProbabilities
from fabric.inspector import Inspector, Limits
from fabric.reporting import save_json, typical_time


def export(finder: FaultFinder, limits: Limits, folder: Path) -> Path:
    """The photo's height and width stay free, so photos of any shape fit."""
    folder.mkdir(parents=True, exist_ok=True)
    file = folder / "finder.onnx"
    height, width = (torch.export.Dim(name, min=2, max=256) for name in ("rows", "columns"))
    torch.onnx.export(
        WithProbabilities(finder).eval(),
        (torch.zeros(1, 576, 768, 3, dtype=torch.uint8),),
        str(file),
        input_names=["photo"],
        output_names=["fault", "names"],
        dynamic_shapes={"photo": {1: 32 * height, 2: 32 * width}},
        external_data=False,
        dynamo=True,
    )
    remove_notes(file)
    limits.save(folder / "finder.json")
    return file


def remove_notes(file: Path) -> None:
    """PyTorch notes for every step which line of code made it, with the folders of this computer.
    Nothing reads these notes, and the finished model is public."""
    model = onnx.load(file)
    for step in model.graph.node:
        step.ClearField("metadata_props")
    onnx.save(model, file)


def check_export(
    finder: FaultFinder,
    folder: Path,
    photos: Sequence[Photo],
    pixels: Pixels,
    kinds: Sequence[str],
    marking: Marking,
    out: Path,
) -> dict[str, Any]:
    """Do both versions give the same answers, and how fast are they?"""
    inspector = Inspector(folder)
    with_pytorch = [maps_of(finder, pixels(p)) for p in photos]
    with_onnx = [Maps(*inspector.maps(np.asarray(pixels(p)))) for p in photos]
    seen = [
        [(s.marks, s.found, s.named) for s in score_all(photos, maps, kinds, marking)]
        for maps in (with_pytorch, with_onnx)
    ]
    sample = [np.array(pixels(p)) for p in photos[:12]]
    result = {
        "photos": len(photos),
        "largest_difference_in_the_fault_map": max(
            float(np.abs(a.fault - b.fault).max())
            for a, b in zip(with_pytorch, with_onnx, strict=True)
        ),
        "photos_with_other_marks_or_names": sum(a != b for a, b in zip(*seen, strict=True)),
        "megabytes": (folder / "finder.onnx").stat().st_size / 1e6,
        "numbers_in_the_network": sum(p.numel() for p in finder.parameters()),
        "milliseconds_per_photo": {
            "PyTorch": typical_time(lambda photo: maps_of(finder, photo), sample),
            "ONNX Runtime, 2 threads, as in the app": typical_time(inspector.maps, sample),
        },
        "measured_on": "an ordinary laptop without a graphics card (Intel Core i5, 8th generation)",
    }
    save_json(out / "export.json", result)
    return result
