"""The yardstick: how good is a method at finding and naming faults?

The rules, in plain words:

- OVERLAP is the area that a mark and a label share, divided by their joined area (also known as
  IoU).
- A fault counts as FOUND when a mark overlaps it by at least a tenth.
- A mark that overlaps no fault by at least a tenth is a FALSE ALARM. Marking the whole photo is
  one false alarm, and finds nothing.
- The usual limit is a half. That is too strict here: most labels are loose rectangles with plain
  cloth inside, so a mark can lie exactly on the fault and still fail. `found_at_half` reports it
  all the same.
- FIT is the overlap of everything marked with everything labelled.
- A NAME is right when the mark that overlaps the fault most has the fault's name.

Photos taken seconds apart look nearly the same, so they don't count as independent evidence: the
margins of error redraw whole groups of near-identical photos, not single photos.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import cv2
import numpy as np

from fabric.regions import Region

ENOUGH = 0.1


@dataclass(frozen=True)
class TrueFault:
    kind: str
    mask: np.ndarray


@dataclass
class PhotoScore:
    photo: str
    group: str
    kinds: list[str] = field(default_factory=list)  # the labelled faults
    found: list[bool] = field(default_factory=list)
    overlap: list[float] = field(default_factory=list)  # with the mark that fits best
    named: list[str | None] = field(default_factory=list)  # the name given to each found fault
    name_certainty: list[float] = field(default_factory=list)
    marks: int = 0
    false_alarms: int = 0
    shared_area: int = 0
    joined_area: int = 0


def draw(outline: np.ndarray, height: int, width: int) -> np.ndarray:
    """An outline (x and y as shares of the photo) as a True/False picture."""
    canvas = np.zeros((height, width), np.uint8)
    points = np.round(np.asarray(outline, np.float64) * [width - 1, height - 1]).astype(np.int32)
    cv2.fillPoly(canvas, [points], 1)
    cv2.polylines(canvas, [points], True, 1)  # so that a very thin fault never disappears
    return canvas.astype(bool)


def score_photo(
    photo: str, group: str, faults: Sequence[TrueFault], regions: Sequence[Region]
) -> PhotoScore:
    score = PhotoScore(photo, group, marks=len(regions))
    shapes = [f.mask.shape for f in faults] + [r.shape for r in regions]
    marked = np.zeros(shapes[0] if shapes else (1, 1), bool)
    labelled = np.zeros_like(marked)
    for region in regions:
        marked[region.box] |= region.part
    sizes = [r.size for r in regions]
    right: set[int] = set()  # the marks that lie on a fault
    for fault in faults:
        labelled |= fault.mask
        shared = np.array([r.shared_with(fault.mask) for r in regions])
        overlap = shared / (np.array(sizes) + np.count_nonzero(fault.mask) - shared)
        right.update(np.flatnonzero(overlap >= ENOUGH).tolist())
        best = regions[overlap.argmax()] if overlap.max(initial=0) >= ENOUGH else None
        score.kinds.append(fault.kind)
        score.found.append(best is not None)
        score.overlap.append(float(overlap.max(initial=0)))
        score.named.append(best.name if best else None)
        score.name_certainty.append(best.name_certainty if best else 0.0)
    score.false_alarms = len(regions) - len(right)
    score.shared_area = int(np.count_nonzero(marked & labelled))
    score.joined_area = int(np.count_nonzero(marked | labelled))
    return score


def share(part: float, whole: float) -> float | None:
    return part / whole if whole else None


def summarize(scores: Sequence[PhotoScore]) -> dict[str, float | None]:
    """All shares are 0 to 1; None means there was nothing to measure."""
    faults = sum(len(s.kinds) for s in scores)
    found = sum(sum(s.found) for s in scores)
    marks = sum(s.marks for s in scores)
    false_alarms = sum(s.false_alarms for s in scores)
    can_name = any(name for s in scores for name in s.named)
    right = sum(k == n for s in scores for k, n in zip(s.kinds, s.named, strict=True))
    clean = [s for s in scores if not s.kinds]
    recall = share(found, faults)
    precision = share(marks - false_alarms, marks)
    both = None
    if recall is not None:
        both = 0.0 if not recall or not precision else 2 * recall * precision / (recall + precision)
    return {
        "photos": len(scores),
        "faults": faults,
        "found": recall,
        "found_at_half": share(sum(o >= 0.5 for s in scores for o in s.overlap), faults),
        "marks_right": precision,
        "balance": both,  # one number for choosing between versions: high only if both are high
        "false_alarms_per_photo": share(false_alarms, len(scores)),
        "fit": share(sum(s.shared_area for s in scores), sum(s.joined_area for s in scores)),
        "named_right": share(right, found) if can_name else None,
        "found_and_named_right": share(right, faults) if can_name else None,
        "quiet_when_clean": share(sum(s.marks == 0 for s in clean), len(clean)),
    }


def by_kind(scores: Sequence[PhotoScore]) -> dict[str, dict[str, float | None]]:
    table: dict[str, dict[str, float | None]] = {}
    for kind in sorted({k for s in scores for k in s.kinds}):
        rows = [
            (f, n)
            for s in scores
            for k, f, n in zip(s.kinds, s.found, s.named, strict=True)
            if k == kind
        ]
        found = sum(f for f, _ in rows)
        table[kind] = {
            "faults": len(rows),
            "found": share(found, len(rows)),
            "named_right": share(sum(n == kind for _, n in rows), found),
        }
    return table


def margin(
    scores: Sequence[PhotoScore],
    measure: Callable[[Sequence[PhotoScore]], float | None],
    *,
    rounds: int = 1000,
    seed: int = 0,
) -> tuple[float, float] | None:
    """The range that holds the measure in 95 of 100 redraws of the groups of photos."""
    groups: dict[str, list[PhotoScore]] = {}
    for s in scores:
        groups.setdefault(s.group, []).append(s)
    pools = list(groups.values())
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(rounds):
        drawn = [s for i in rng.integers(0, len(pools), len(pools)) for s in pools[i]]
        value = measure(drawn)
        if value is not None:
            values.append(value)
    if not values:
        return None
    low, high = np.percentile(values, [2.5, 97.5])
    return float(low), float(high)


def share_right(right: dict[str, bool], groups: dict[str, str]) -> dict[str, float | int]:
    """The share of right answers, one per photo, with the same margin of error."""
    pools: dict[str, list[bool]] = {}
    for photo, value in right.items():
        pools.setdefault(groups[photo], []).append(value)
    lists = list(pools.values())
    rng = np.random.default_rng(0)
    redrawn = [
        np.mean([v for i in rng.integers(0, len(lists), len(lists)) for v in lists[i]])
        for _ in range(1000)
    ]
    low, high = np.percentile(redrawn, [2.5, 97.5])
    return {"right": np.mean(list(right.values())), "low": low, "high": high, "photos": len(right)}
