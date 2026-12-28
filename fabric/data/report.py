"""Phase 1: what is in the photos, before any model is trained."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Sequence
from pathlib import Path

import cv2
import numpy as np

from fabric.config import Settings
from fabric.data.photos import Photo, of_split
from fabric.data.same_cloth import CleanSet, example_pairs, report
from fabric.faults import label
from fabric.pixels import read_photo, resize, save_jpeg
from fabric.quality import brightness, problem_with, sharpness
from fabric.reporting import percent, save_json, save_text, table

SPLITS = ("train", "validation", "test")


def describe(
    photos: Sequence[Photo], found: CleanSet, pixels: Callable[[Photo], np.ndarray], out: Path
) -> dict:
    """photos: the set as published. found: the same without the look-alikes."""
    factories = sorted({p.factory for p in photos})
    kinds = sorted({k for p in photos for k in p.kinds})
    faults = [(p, f) for p in photos for f in p.faults]
    result = {
        "photos": {s: len(of_split(photos, s)) for s in SPLITS},
        "faults": {s: sum(len(p.faults) for p in of_split(photos, s)) for s in SPLITS},
        "photos_without_a_fault": sum(not p.faults for p in photos),
        "faults_with_a_drawn_outline": sum(f.drawn for _, f in faults),
        "faults_with_a_rectangle": sum(not f.drawn for _, f in faults),
        "photos_by_kind_and_factory": {
            k: {f: sum(k in p.kinds for p in photos if p.factory == f) for f in factories}
            for k in kinds
        },
        "photos_by_phone_and_factory": {
            phone: {f: sum(p.phone == phone for p in photos if p.factory == f) for f in factories}
            for phone in sorted({p.phone for p in photos})
        },
        "size_by_kind": {k: sizes([f.area for _, f in faults if f.kind == k]) for k in kinds},
        "size_of_all": sizes([f.area for _, f in faults]),
        "same_cloth": report(found, photos, found.alike),
        "guessing_without_looking": guesses(found.photos),
    }
    save_json(out / "photos.json", result)
    save_text(out / "photos.md", as_text(result, factories))
    pairs = example_pairs(found, pixels)
    if pairs is not None:
        save_jpeg(pairs, out / "same_cloth.jpg")
    return result


def sizes(areas: Sequence[float]) -> dict[str, float]:
    """Shares of the photo's area. Rectangles are counted in full."""
    low, middle, high = np.percentile(areas, [10, 50, 90])
    return {
        "faults": len(areas),
        "small_one": low,
        "typical": middle,
        "large_one": high,
        "below_a_thousandth_of_the_photo": float(np.mean(np.array(areas) < 0.001)),
    }


def guesses(photos: Sequence[Photo]) -> dict[str, dict[str, float]]:
    """How often the fault can be named without looking at the picture at all.

    For each clue (the factory, or the factory and the photo's size in pixels) the guess is the
    kind that was most common with that clue in the training photos. Tested on validation photos.
    """
    single = [p for p in photos if len(p.kinds) == 1]
    train, check = of_split(single, "train"), of_split(single, "validation")
    clues: dict[str, Callable[[Photo], object]] = {
        "always the most common kind": lambda p: None,
        "from the factory": lambda p: p.factory,
        "from the factory and the photo's size": lambda p: (p.factory, p.width, p.height),
    }
    result = {}
    for name, clue in clues.items():
        seen: dict[object, Counter[str]] = {}
        for p in train:
            seen.setdefault(clue(p), Counter())[p.kinds[0]] += 1
        usual = Counter(p.kinds[0] for p in train).most_common(1)[0][0]
        right = [
            p.kinds[0] == (seen[clue(p)].most_common(1)[0][0] if clue(p) in seen else usual)
            for p in check
        ]
        result[name] = {"right": float(np.mean(right)), "photos": len(check)}
    return result


def as_text(r: dict, factories: Sequence[str]) -> str:
    kinds = r["photos_by_kind_and_factory"]
    same = r["same_cloth"]
    out_by, left = same["left_out"], same["photos_left"]
    parts = [
        "# What is in the photos",
        "Made by `fabric photos`. The numbers are in photos.json.",
        table(
            ["", *SPLITS],
            [
                ["Photos", *(r["photos"][s] for s in SPLITS)],
                ["Faults", *(r["faults"][s] for s in SPLITS)],
            ],
        ),
        f"Only {r['faults_with_a_drawn_outline']} faults have an outline that somebody drew. The "
        f"other {r['faults_with_a_rectangle']} are marked with a rectangle, which also contains "
        f"plain cloth. {r['photos_without_a_fault']} photos have no fault at all.",
        "## Which fault comes from which factory",
        table(
            ["Photos with this fault", *factories],
            [[label(k), *(row[f] or "" for f in factories)] for k, row in kinds.items()],
        ),
        "Most kinds come from one factory only. This is the trap: whoever recognises the factory "
        "almost knows the fault.",
        "## How often the fault can be guessed without looking",
        table(
            ["Clue", "Right (validation photos)"],
            [[k, percent(v["right"])] for k, v in r["guessing_without_looking"].items()],
        ),
        "## How large the faults are",
        table(
            ["Fault", "Faults", "Typical size", "Small ones (1 in 10 is smaller)"],
            [
                [
                    label(k),
                    s["faults"],
                    f"{100 * s['typical']:.2f}%",
                    f"{100 * s['small_one']:.2f}%",
                ]
                for k, s in r["size_by_kind"].items()
            ],
        ),
        "Sizes are shares of the photo's area.",
        "## The same cloth on both sides of the split",
        "The authors kept near-identical photos on one side of the split. Our own check compares "
        "the fine structure of the cloth and finds more: the same scene in other colours, and the "
        "same piece of cloth with another fault on it. "
        f"{same['pairs_above_the_limit_across_splits']} such pairs cross the split. A model could "
        "score on them by remembering the cloth.",
        "![Left: training photos. Right: their twins in the validation photos.](same_cloth.jpg)",
        "Left: training photos. Right: their twins in the validation photos. (Photos: BDFD9, CC BY "
        "4.0, made smaller.)",
        f"So {out_by.get('train', 0)} training photos and {out_by.get('validation', 0)} validation "
        "photos are left out of everything that follows. The test photos stay as published. That "
        f"leaves {left['train']} photos for training, {left['validation']} for validation and "
        f"{left['test']} for the test.",
        f"How the limit was chosen: of {same['pairs_from_different_factories']:,} pairs of photos "
        "from two different factories, which can't show the same cloth, only "
        f"{len(same['of_these_above_the_limit'])} are above it. Both contain a photo that is in "
        "the set twice, under two factories.",
    ]
    return "\n\n".join(parts)


# --- The limits for photos that are too dark, too bright or too blurred ---------------------------


def describe_quality(photos: Sequence[Photo], settings: Settings, out: Path) -> dict:
    """Would the app refuse good photos? Would it refuse bad ones? Measured on training photos:
    as they are, and spoiled on purpose."""
    spoiled: dict[str, Callable[[np.ndarray], np.ndarray]] = {
        "as they are": lambda photo: photo,
        "out of focus": lambda photo: cv2.GaussianBlur(resize(photo, 640), (0, 0), 3),
        "a tenth of the light": lambda photo: photo // 10,
    }
    seen: dict[str, list[tuple[float, float, bool]]] = {name: [] for name in spoiled}
    for photo in photos:
        pixels = read_photo(photo.path)
        for name, change in spoiled.items():
            changed = change(pixels)
            refused = problem_with(changed, settings) is not None
            seen[name].append((brightness(changed), sharpness(changed), refused))
    result = {
        "photos": len(photos),
        "limits": {
            "darkest_ok": settings.darkest_ok,
            "brightest_ok": settings.brightest_ok,
            "least_sharp_ok": settings.least_sharp_ok,
        },
        "measured": {
            name: {
                "brightness": np.percentile([r[0] for r in rows], [0, 50, 100]).tolist(),
                "sharpness": np.percentile([r[1] for r in rows], [0, 50, 100]).tolist(),
                "refused": float(np.mean([r[2] for r in rows])),
            }
            for name, rows in seen.items()
        },
    }
    save_json(out / "photo_quality.json", result)
    rows = [
        [name, *(" / ".join(f"{x:.1f}" for x in v[m]) for m in ("brightness", "sharpness"))]
        + [percent(v["refused"])]
        for name, v in result["measured"].items()
    ]
    text = [
        "# When the app refuses a photo",
        "Made by `fabric photo-quality`. The numbers are in photo_quality.json.",
        f"Measured on {len(photos)} training photos, as they are and spoiled on purpose. "
        "Brightness and sharpness: lowest / middle / highest.",
        table(["Photos", "Brightness", "Sharpness", "Refused"], rows),
        f"The app refuses a photo darker than {settings.darkest_ok:g}, brighter than "
        f"{settings.brightest_ok:g} or less sharp than {settings.least_sharp_ok:g}.",
    ]
    save_text(out / "photo_quality.md", "\n\n".join(text))
    return result
