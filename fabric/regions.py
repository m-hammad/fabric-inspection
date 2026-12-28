"""From a map ("how likely is a fault here?") to the places that get marked.

Everything that marks faults goes through here: the simple method, the PyTorch model, the phone
model and the running app. So the tests measure exactly what the user sees.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np


@dataclass(frozen=True)
class Region:
    """One marked place on a photo. It keeps only its own small box instead of a picture of the
    whole photo: a noisy map can have hundreds of marks."""

    box: tuple[slice, slice]  # its rows and columns on the photo
    part: np.ndarray  # inside the box: True where the place is
    shape: tuple[int, int]  # height and width of the whole map
    certainty: float  # average of the map inside the place, 0 to 1
    names: dict[str, float] = field(default_factory=dict)  # each kind of fault and its share

    @classmethod
    def of(
        cls, mask: np.ndarray, certainty: float, names: dict[str, float] | None = None
    ) -> Region:
        """From a True/False picture of the whole photo."""
        rows, columns = np.flatnonzero(mask.any(1)), np.flatnonzero(mask.any(0))
        box = (slice(rows[0], rows[-1] + 1), slice(columns[0], columns[-1] + 1))
        return cls(box, mask[box], mask.shape, certainty, names or {})

    @property
    def mask(self) -> np.ndarray:
        full = np.zeros(self.shape, bool)
        full[self.box] = self.part
        return full

    @property
    def size(self) -> int:
        return int(np.count_nonzero(self.part))

    def shared_with(self, mask: np.ndarray) -> int:
        """How many of its pixels are also True in a picture of the whole photo."""
        return int(np.count_nonzero(self.part & mask[self.box]))

    @property
    def name(self) -> str | None:
        """The likeliest kind of fault, or None for a method that can't name faults."""
        return max(self.names, key=self.names.get) if self.names else None

    @property
    def name_certainty(self) -> float:
        return max(self.names.values(), default=0.0)

    def outline(self) -> list[list[float]]:
        """The largest outer edge as [x, y] points, in shares of the photo's width and height."""
        height, width = self.shape
        corner = (self.box[1].start, self.box[0].start)
        edges, _ = cv2.findContours(
            self.part.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE, offset=corner
        )
        edge = max(edges, key=cv2.contourArea)
        edge = cv2.approxPolyDP(edge, 0.004 * (height + width) / 2, True)
        return [[round(x / width, 4), round(y / height, 4)] for x, y in edge.reshape(-1, 2)]


def find_regions(
    fault_map: np.ndarray,
    threshold: float,
    *,
    min_area: float = 0.0005,
    name_maps: np.ndarray | None = None,
    names: tuple[str, ...] = (),
) -> list[Region]:
    """Marks every connected place where the map reaches the threshold, largest first.

    min_area is a share of the photo; smaller specks are ignored. name_maps holds one map per kind
    of fault (kinds first), and its values are averaged inside each place.
    """
    height, width = fault_map.shape
    marked = (fault_map >= threshold).astype(np.uint8)
    # A long line often breaks into pieces: join the ones that nearly touch.
    gap = max(3, round(0.012 * max(height, width))) | 1
    marked = cv2.morphologyEx(marked, cv2.MORPH_CLOSE, np.ones((gap, gap), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(marked, connectivity=8)

    regions = []
    for i in range(1, count):  # 0 is the plain cloth
        left, top, wide, high, size = stats[i]
        if size < min_area * height * width:
            continue
        box = (slice(top, top + high), slice(left, left + wide))
        part = labels[box] == i
        weight = fault_map[box][part].astype(np.float64)  # exact sums, also over many pixels
        shares: dict[str, float] = {}
        if name_maps is not None:
            inside = name_maps[(slice(None), *box)][:, part]
            per_name = (inside * weight).sum(axis=1) / max(weight.sum(), 1e-9)
            shares = {name: float(value) for name, value in zip(names, per_name, strict=True)}
        regions.append(Region(box, part, (height, width), float(weight.mean()), shares))
    return sorted(regions, key=lambda r: r.size, reverse=True)
