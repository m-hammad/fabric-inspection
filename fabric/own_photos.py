"""Scores the finished model on photos that the owner of this project took.

No model ever trains on them. Each photo goes into the folder of its fault (data/own/Hole,
data/own/Slub, ...); cloth without a fault goes into data/own/No fault. Outlines would take hours
to draw, so only two things are scored for each photo: was something marked (or, on plain cloth,
nothing), and was the name right? Whether a mark is in the right place is for a person to see:
data/own/marked.jpg shows every photo with its marks. It stays out of Git, like the photos.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw

from fabric.config import Settings
from fabric.faults import fault_kinds, label
from fabric.inspector import Inspector, Look
from fabric.pixels import NotAPhoto, read_photo, resize, save_jpeg
from fabric.quality import problem_with
from fabric.reporting import percent, save_json, save_text, table
from fabric.scoring import share_right

NO_FAULT = "No fault"
WIDE, HIGH, TEXT = 320, 320, 40  # one photo on the overview, and the two lines under it


def make_folders(folder: Path) -> bool:
    """Makes one folder per kind of fault. False when there are photos already."""
    names = [*(kind.label for kind in fault_kinds().values()), NO_FAULT]
    for name in names:
        (folder / name).mkdir(parents=True, exist_ok=True)
    return not any(path.is_file() for name in names for path in (folder / name).iterdir())


def run(folder: Path, inspector: Inspector, settings: Settings, out: Path) -> dict[str, Any]:
    by_label = {kind.label: kind.name for kind in fault_kinds().values()} | {NO_FAULT: None}
    marked: dict[str, bool] = {}  # photos with a fault: was anything marked?
    quiet: dict[str, bool] = {}  # plain cloth: was nothing marked?
    shown: dict[str, bool] = {}  # marked faults where the app shows a name: is it right?
    refused, unreadable, tiles = [], [], []
    per_kind: dict[str, list[bool]] = {}
    for title, kind in by_label.items():
        for path in sorted(p for p in (folder / title).iterdir() if p.is_file()):
            key = f"{title}/{path.name}"
            try:
                photo = read_photo(path)
            except NotAPhoto:
                unreadable.append(key)
                continue
            trouble = problem_with(photo, settings)
            if trouble:
                refused.append(f"{key}: {trouble}")
                continue
            look = inspector.look(photo)
            first = look.marks[0] if look.marks else None
            if kind is None:
                quiet[key] = first is None
            else:
                marked[key] = first is not None
                per_kind.setdefault(kind, []).append(first is not None)
                if first and first["sure"]:
                    shown[key] = first["name"] == kind
            tiles.append(tile(photo, look, title, first))

    result = {
        "photos": len(tiles),
        "refused": len(refused),
        "unreadable": len(unreadable),
        "faults_marked": with_margin(marked),
        "plain_cloth_left_alone": with_margin(quiet),
        "shown_names_right": with_margin(shown),
        "by_kind": {k: {"photos": len(v), "marked": sum(v)} for k, v in per_kind.items()},
    }
    if tiles:
        save_jpeg(overview(tiles), folder / "marked.jpg")
    save_json(out / "own_photos.json", result)
    save_text(out / "own_photos.md", as_text(result))
    for line in (*refused, *(f"{key}: can't be read, save it as JPEG" for key in unreadable)):
        print(line)
    return result


def with_margin(right: dict[str, bool]) -> dict[str, float | int] | None:
    return share_right(right, {key: key for key in right}) if right else None


def tile(photo: np.ndarray, look: Look, title: str, first: dict[str, Any] | None) -> np.ndarray:
    """One small photo with its marks, what it shows, and what the model said."""
    small = resize(photo, WIDE).copy()
    height, width = small.shape[:2]
    for mark in look.marks:
        points = np.round(np.array(mark["outline"]) * [width, height]).astype(np.int32)
        cv2.polylines(small, [points], True, (11, 20, 40), 4, cv2.LINE_AA)
        cv2.polylines(small, [points], True, (242, 184, 75), 2, cv2.LINE_AA)
    canvas = np.full((HIGH + TEXT, WIDE, 3), 255, np.uint8)
    canvas[:height, :width] = small
    answer = "nothing marked"
    if first:
        answer = label(first["name"]) if first["sure"] else "marked, not sure which fault"
    image = Image.fromarray(canvas)
    pen = ImageDraw.Draw(image)
    pen.text((4, HIGH + 4), f"Shows: {title}", fill=(23, 35, 60))
    pen.text((4, HIGH + 20), f"Model: {answer}", fill=(23, 35, 60))
    return np.asarray(image)


def overview(tiles: list[np.ndarray], across: int = 5) -> np.ndarray:
    empty = np.full_like(tiles[0], 255)
    padded = [*tiles, *[empty] * (-len(tiles) % across)]
    rows = [np.hstack(padded[i : i + across]) for i in range(0, len(padded), across)]
    return np.vstack(rows)


def as_text(r: dict[str, Any]) -> str:
    names = {
        "faults_marked": "Photos with a fault: something is marked",
        "plain_cloth_left_alone": "Plain cloth: nothing is marked",
        "shown_names_right": "When the app shows a name: it is right",
    }
    rows = [
        [text, r[key]["photos"], percent(r[key]["right"])]
        + [f"{percent(r[key]['low'])} to {percent(r[key]['high'])}"]
        for key, text in names.items()
        if r[key]
    ]
    kinds = [[label(k), v["photos"], v["marked"]] for k, v in r["by_kind"].items()]
    return "\n\n".join(
        [
            "# My own photos",
            "Made by `fabric own-photos`. The numbers are in own_photos.json.",
            f"{r['photos']} photos, taken for this project. No model was trained on them. "
            f"{r['refused']} more were refused as too dark, too bright or blurred.",
            table(["", "Photos", "Share", "Margin of error"], rows),
            "Whether a mark is in the right place isn't scored here.",
            table(["Fault", "Photos", "Marked"], kinds),
        ]
    )
