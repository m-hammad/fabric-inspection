"""Comparing methods fairly: the same photos, the same rules, limits chosen in the same way.

A method turns a photo into maps: how likely is a fault at each place, and which one. Two limits
then decide what gets marked. Every method gets the limits that suit it best on the validation
photos, so that no method loses only because of a badly chosen limit.

This file needs neither PyTorch nor TensorFlow: both models and the simple method go through it.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from fabric.baseline import oddness
from fabric.data.photos import Photo
from fabric.data.prepared import LONGER_SIDE
from fabric.faults import label
from fabric.regions import Region, find_regions
from fabric.reporting import percent, save_json, save_text, table
from fabric.scoring import (
    PhotoScore,
    TrueFault,
    by_kind,
    draw,
    margin,
    score_photo,
    summarize,
)

MARK_FROM = (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95)
MIN_AREA = (0.0001, 0.0002, 0.0004, 0.0008, 0.0016, 0.0032, 0.0064)
MEASURES = ("found", "found_at_half", "marks_right", "balance", "named_right", "quiet_when_clean")
SURE_ENOUGH = 0.98  # when the app shows a name, it should be right 98 times out of 100


@dataclass(frozen=True)
class Maps:
    """A method's answer for one photo, before anything is marked."""

    fault: np.ndarray  # height x width, 0 to 1
    names: np.ndarray | None = None  # kinds x height x width, or None if it can't name faults
    stride: int = 1  # the names may be coarser: one of their cells covers this many of `fault`

    def full_names(self) -> np.ndarray:
        """The names at the size of the fault map."""
        names = self.names.astype(np.float32)
        if self.stride == 1:
            return names
        height, width = self.fault.shape
        shape = (names.shape[2] * self.stride, names.shape[1] * self.stride)
        full = cv2.resize(np.moveaxis(names, 0, 2), shape, interpolation=cv2.INTER_LINEAR)
        return np.moveaxis(full, 2, 0)[:, :height, :width]

    def compact(self) -> Maps:
        """Half the memory, for keeping the maps of hundreds of photos."""
        names = None if self.names is None else self.names.astype(np.float16)
        return Maps(self.fault.astype(np.float16), names, self.stride)


@dataclass(frozen=True)
class Marking:
    """From which value a place is marked, and how small a mark may be (as a share of the photo)."""

    mark_from: float
    min_area: float


Method = Callable[[np.ndarray], Maps]
Pixels = Callable[[Photo], np.ndarray]


def simple_method(photo: np.ndarray) -> Maps:
    return Maps(oddness(np.asarray(photo)))


# --- Scores ---------------------------------------------------------------------------------------


def grid(photo: Photo) -> tuple[int, int]:
    """Height and width at which areas are compared: the same for every method."""
    scale = min(1.0, LONGER_SIDE / max(photo.width, photo.height))
    return max(1, round(photo.height * scale)), max(1, round(photo.width * scale))


def marks(maps: Maps, kinds: Sequence[str], marking: Marking) -> list[Region]:
    named: dict[str, Any] = {}
    if maps.names is not None:
        named = {"name_maps": maps.full_names(), "names": tuple(kinds)}
    fault = maps.fault.astype(np.float32)
    return find_regions(fault, marking.mark_from, min_area=marking.min_area, **named)


def labelled(photo: Photo) -> list[TrueFault]:
    return [TrueFault(f.kind, draw(f.outline, *grid(photo))) for f in photo.faults]


def score_marks(photo: Photo, faults: Sequence[TrueFault], regions: Sequence[Region]) -> PhotoScore:
    height, width = grid(photo)
    if regions and regions[0].shape != (height, width):  # the phone marks on a coarser grid
        how = {"dsize": (width, height), "interpolation": cv2.INTER_NEAREST}
        regions = [
            Region.of(cv2.resize(r.mask.astype(np.uint8), **how) > 0, r.certainty, r.names)
            for r in regions
        ]
    return score_photo(photo.id, photo.group, faults, regions)


def score(photo: Photo, maps: Maps, kinds: Sequence[str], marking: Marking) -> PhotoScore:
    return score_marks(photo, labelled(photo), marks(maps, kinds, marking))


def score_all(
    photos: Iterable[Photo], maps: Iterable[Maps], kinds: Sequence[str], marking: Marking
) -> list[PhotoScore]:
    return [score(p, m, kinds, marking) for p, m in zip(photos, maps, strict=True)]


def with_margins(scores: Sequence[PhotoScore]) -> dict[str, Any]:
    """The scores, each with the range that holds it in 95 of 100 redraws of the photos."""
    result: dict[str, Any] = summarize(scores)
    for measure in MEASURES:
        if result[measure] is not None:
            result[f"{measure}_margin"] = margin(
                scores, lambda s, m=measure: summarize(s)[m], rounds=400
            )
    return result


def report_simple_method(photos: Sequence[Photo], pixels: Pixels, out: Path) -> dict[str, Any]:
    """Phase 1: the scores to beat."""
    maps = [simple_method(pixels(p)).compact() for p in photos]
    marking, tried = choose_marking(photos, maps)
    scores = score_all(photos, maps, (), marking)
    result = {
        **with_margins(scores),
        "marking": asdict(marking),
        "by_kind": by_kind(scores),
        "limits_tried": tried,
    }
    save_json(out / "simple_method.json", result)
    low, high = result["found_margin"]
    text = [
        "# The simple method",
        "Made by `fabric simple-method`. The numbers are in simple_method.json.",
        f"It marks every place that looks unlike the rest of the cloth. On {len(photos)} "
        f"validation photos it finds {percent(result['found'])} of the faults (margin of error: "
        f"{percent(low)} to {percent(high)}). {percent(result['marks_right'])} of its marks lie on "
        f"a fault, and it raises {result['false_alarms_per_photo']:.1f} false alarms per photo. It "
        "can't name a fault.",
        table(
            ["Fault", "Faults", "Found"],
            [[label(k), v["faults"], percent(v["found"])] for k, v in result["by_kind"].items()],
        ),
        f"Limits, chosen on the same photos: marked from {marking.mark_from}, at least "
        f"{100 * marking.min_area:.3f}% of the photo.",
    ]
    save_text(out / "simple_method.md", "\n\n".join(text))
    return result


# --- Choosing the limits (always on validation photos) --------------------------------------------


def choose_marking(
    photos: Sequence[Photo], maps: Sequence[Maps]
) -> tuple[Marking, list[dict[str, Any]]]:
    """Tries all combinations and takes the one with the best balance between finding faults and
    not raising false alarms. Names play no part in it."""
    tried = []
    faults = [labelled(p) for p in photos]
    for mark_from in MARK_FROM:
        all_marks = [marks(Maps(m.fault), (), Marking(mark_from, min(MIN_AREA))) for m in maps]
        for min_area in MIN_AREA:
            large_enough = [
                [r for r in found if r.size >= min_area * r.shape[0] * r.shape[1]]
                for found in all_marks
            ]
            scores = summarize(
                [score_marks(p, f, r) for p, f, r in zip(photos, faults, large_enough, strict=True)]
            )
            wanted = ("found", "marks_right", "balance", "false_alarms_per_photo", "fit")
            tried.append(
                {"mark_from": mark_from, "min_area": min_area, **{k: scores[k] for k in wanted}}
            )
    best = max(tried, key=lambda row: row["balance"] or 0)
    return Marking(best["mark_from"], best["min_area"]), tried


def choose_name_limit(scores: Sequence[PhotoScore]) -> tuple[float, list[dict[str, Any]]]:
    """The lowest certainty from which the shown names are right at least 98 times out of 100.
    Below it, the app says "not sure" and a person has to name the fault."""
    given = [
        (certainty, name == kind)
        for s in scores
        for kind, name, certainty in zip(s.kinds, s.named, s.name_certainty, strict=True)
        if name is not None
    ]
    rows = []
    for limit in np.arange(0.2, 1.0, 0.05).round(2):
        shown = [right for certainty, right in given if certainty >= limit]
        rows.append(
            {
                "name_from": float(limit),
                "names_shown": len(shown) / max(1, len(given)),
                "shown_names_right": float(np.mean(shown)) if shown else None,
            }
        )
    good = [r for r in rows if (r["shown_names_right"] or 0) >= SURE_ENOUGH]
    return (good[0] if good else rows[-1])["name_from"], rows
