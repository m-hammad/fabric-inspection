"""Phase 4 as a whole: the small model is trained twice, shrunk, compared and put on the phone page.

Only training and validation photos are used here, like in phase 3.
"""

from __future__ import annotations

import json
import logging
import shutil
from collections.abc import Sequence
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np

from fabric.comparing import Maps, Marking, Pixels
from fabric.config import Settings
from fabric.data.photos import Photo, of_split
from fabric.faults import label
from fabric.inspector import Inspector
from fabric.phone.compare import compare, save
from fabric.phone.train import PhonePlan, load, train
from fabric.web.stamp import stamp

log = logging.getLogger(__name__)
PLANS = (PhonePlan("phone-helped", helped=True), PhonePlan("phone-alone", helped=False))
SIDES = (384, 512, 640)  # the photo becomes a square of this size; larger is better but slower
# Decided before any result was known: the phone gets the fastest version whose balance is at most
# this much below the best one.
CLOSE_ENOUGH = 0.02


def train_both(
    photos: Sequence[Photo], pixels: Pixels, kinds: Sequence[str], runs: Path, models: Path
) -> None:
    """With and without the finder's help. Finished ones are skipped, stopped ones continue."""
    finder = Inspector(models)
    for plan in PLANS:
        train(plan, photos, pixels, kinds, lambda photo: Maps(*finder.maps(photo)), runs)


def shrink_and_choose(
    photos: Sequence[Photo], pixels: Pixels, kinds: Sequence[str], settings: Settings, page: Path
) -> dict[str, Any]:
    from fabric.phone.shrink import shrink, unshrunk

    runs, models = settings.runs_dir, settings.models_dir
    known, check = of_split(photos, "train"), of_split(photos, "validation")
    # The converter watches the network look at these to choose its steps.
    examples = [known[i] for i in np.random.default_rng(0).permutation(len(known))[:100]]
    weights = {plan.name: runs / plan.name / "phone.weights.h5" for plan in PLANS}
    files = {}
    for name, file in weights.items():
        for side in SIDES:
            model = load(file, len(kinds), side)
            shrunk = shrink(model, (pixels(p) for p in examples), file.parent / f"{side}.tflite")
            files[f"{name}, {side} px"] = shrunk

    inspector = Inspector(models)
    limits = inspector.limits
    finder = (
        lambda photo: Maps(*inspector.maps(photo)),
        Marking(limits.mark_from, limits.min_area),
        models / "finder.onnx",
    )
    rows = compare(files, finder, check, pixels, kinds)
    chosen = choose({name: rows[name] for name in files})
    plan, side = chosen.split(", ")[0], rows[chosen]["side"]
    whole = unshrunk(load(weights[plan], len(kinds), side), runs / plan / f"{side}-float.tflite")
    rows |= compare({f"{chosen}, before shrinking": whole}, None, check, pixels, kinds)

    result = {"models": rows, "chosen": chosen, "close_enough": CLOSE_ENOUGH, "photos": len(check)}
    save(result, settings.reports_dir / "phase4")
    put_on_page(files[chosen], rows[chosen], kinds, settings, page)
    return result


def choose(rows: dict[str, dict[str, Any]]) -> str:
    best = max(v["balance"] for v in rows.values())
    good = {name: v for name, v in rows.items() if v["balance"] >= best - CLOSE_ENOUGH}
    return min(good, key=lambda name: good[name]["milliseconds"])


def put_on_page(
    file: Path, row: dict[str, Any], kinds: Sequence[str], settings: Settings, page: Path
) -> None:
    """The model, and everything the page has to know about it."""
    from fabric.phone.model import STRIDE

    (page / "model").mkdir(exist_ok=True)
    shutil.copyfile(file, page / "model" / "phone.tflite")
    about = {
        "version": f"phone-{date.today().isoformat()}",
        "input_side": row["side"],
        "map_side": row["side"] // STRIDE,
        "names": list(kinds),
        "labels": {kind: label(kind) for kind in kinds},
        **row["marking"],
        "name_from": row["name_from"],
        "darkest_ok": settings.darkest_ok,
        "brightest_ok": settings.brightest_ok,
        "least_sharp_ok": settings.least_sharp_ok,
    }
    text = json.dumps(about, indent=2) + "\n"
    (page / "model" / "phone.json").write_bytes(text.encode())
    stamp(page, write=True)
