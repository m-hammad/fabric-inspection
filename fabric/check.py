"""A quick test of the finished models on a few small photos. CI runs it on every change.

It can't say how good a model is: a handful of photos is far too few. It catches a model that
suddenly got worse, for example because of a broken export, swapped colours or changed limits.
After a change that is meant to be there, `fabric check-model --accept` saves the new results, and
the difference shows up in the review.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from fabric.comparing import Maps, Marking, Method, Pixels, score_all
from fabric.config import PROJECT_ROOT
from fabric.data.photos import Fault, Photo
from fabric.faults import fault_kinds
from fabric.inspector import Inspector
from fabric.phone.look import PhoneModel, load_limits
from fabric.pixels import read_photo, save_jpeg
from fabric.reporting import save_json

CHECKS = PROJECT_ROOT / "checks"
# Another processor rounds a little differently, which can tip one mark over the limit. A broken
# model misses more than that.
SLACK = 1


def pick(photos: Sequence[Photo], pixels: Pixels, folder: Path, per_kind: int = 2) -> int:
    """A few validation photos of every kind, each of another piece of cloth."""
    rng = np.random.default_rng(0)
    order = [photos[i] for i in rng.permutation(len(photos))]
    chosen: dict[str, Photo] = {}
    for kind in fault_kinds():
        others = [p for p in order if p.kinds == (kind,) and p.group not in chosen]
        chosen |= dict(list({p.group: p for p in others}.items())[:per_kind])
    rows = []
    for photo in chosen.values():
        save_jpeg(np.asarray(pixels(photo)), folder / "photos" / f"{photo.id}.jpg", quality=80)
        faults = [{"kind": f.kind, "outline": f.outline.round(4).tolist()} for f in photo.faults]
        rows.append({"photo": photo.id, "factory": photo.factory, "faults": faults})
    (folder / "labels.json").write_bytes((json.dumps(rows, indent=1) + "\n").encode())
    return len(rows)


def load(folder: Path) -> tuple[list[Photo], Pixels]:
    pictures = {}
    photos = []
    for row in json.loads((folder / "labels.json").read_text(encoding="utf-8")):
        path = folder / "photos" / f"{row['photo']}.jpg"
        pictures[row["photo"]] = picture = read_photo(path)
        faults = tuple(Fault(f["kind"], np.array(f["outline"]), True) for f in row["faults"])
        height, width = picture.shape[:2]
        photos.append(
            Photo(
                *(row["photo"], path, "validation", row["factory"], "", row["photo"]),
                *(width, height, faults),
            )
        )
    return photos, lambda photo: pictures[photo.id]


def results(method: Method, marking: Marking, folder: Path) -> dict[str, int]:
    photos, pixels = load(folder)
    maps = [method(pixels(p)) for p in photos]
    scores = score_all(photos, maps, tuple(fault_kinds()), marking)
    return {
        "faults": sum(len(s.kinds) for s in scores),
        "found": sum(sum(s.found) for s in scores),
        "named_right": sum(k == n for s in scores for k, n in zip(s.kinds, s.named, strict=True)),
        "false_alarms": sum(s.false_alarms for s in scores),
    }


def check(folder: Path, models: Path, phone: Path, *, accept: bool) -> list[str]:
    """What got worse, in words. Nothing: all is well."""
    inspector = Inspector(models)
    small = PhoneModel(phone / "phone.tflite")
    limits = load_limits(phone)
    now: dict[str, Any] = {
        "finder": results(
            lambda photo: Maps(*inspector.maps(photo)),
            Marking(inspector.limits.mark_from, inspector.limits.min_area),
            folder,
        ),
        "phone": results(small.maps, Marking(limits["mark_from"], limits["min_area"]), folder),
    }
    file = folder / "expected.json"
    if accept:
        save_json(file, now)
        return []
    before = json.loads(file.read_text(encoding="utf-8"))
    return [text for name in now for text in worse(name, before[name], now[name])]


def worse(name: str, before: dict[str, int], now: dict[str, int]) -> list[str]:
    return [
        f"{name}: {what.replace('_', ' ')} went from {before[what]} to {now[what]}"
        for what, sign in (("found", 1), ("named_right", 1), ("false_alarms", -1))
        if sign * (before[what] - now[what]) > SLACK
    ]
