"""Phase 3 as a whole: which versions are trained, how they are compared, which one is used.

Only training and validation photos are used here. The test photos wait for fabric/final_test.py.
"""

from __future__ import annotations

import functools
import json
import logging
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

from fabric.comparing import (
    Maps,
    Marking,
    Method,
    Pixels,
    choose_marking,
    choose_name_limit,
    score_all,
    simple_method,
    with_margins,
)
from fabric.data.photos import Photo, of_split
from fabric.finder.evaluate import maps_of
from fabric.finder.hard_tests import names_after_moving, names_on_plain_cloth, usual_kinds
from fabric.finder.train import Plan, load_finder, train
from fabric.reporting import percent, save_json, save_text, table
from fabric.scoring import by_kind

log = logging.getLogger(__name__)
FACTORIES = ("F1", "F2", "F3", "F4")
PLANS = (
    *(Plan(f"moved-{seed}", seed=seed) for seed in range(3)),
    *(Plan(f"plain-{seed}", seed=seed, moved=0.0) for seed in range(3)),
    *(Plan(f"without-{factory}", without_factory=factory) for factory in FACTORIES),
)


def train_all(
    photos: Sequence[Photo], pixels: Pixels, kinds: Sequence[str], runs: Path, only: str = ""
) -> None:
    """Every version, one after the other. Finished ones are skipped, stopped ones continue."""
    done = finished(runs)
    for plan in PLANS:
        if plan.name.startswith(only) and plan not in done:
            train(plan, photos, pixels, kinds, runs)


def train_corrected(
    photos: Sequence[Photo],
    corrected: Sequence[Photo],
    pixels: Pixels,
    kinds: Sequence[str],
    runs: Path,
) -> Plan:
    """One more version, which also learns from the photos that people corrected in the app."""
    plan = Plan(f"moved-corrected-{len(corrected)}", corrections=len(corrected))
    if plan not in finished(runs):
        train(plan, [*photos, *corrected], pixels, kinds, runs)
    return plan


def finished(runs: Path) -> list[Plan]:
    """The settings of every run that reached its last step."""
    plans = []
    for file in sorted(runs.glob("*/history.json")):
        saved = json.loads(file.read_text(encoding="utf-8"))
        plan = Plan(**saved["plan"])
        if saved["history"] and saved["history"][-1]["step"] == plan.steps:
            plans.append(plan)
    return plans


def maps_for(method: Method, photos: Sequence[Photo], pixels: Pixels) -> list[Maps]:
    return [method(pixels(p)).compact() for p in photos]


def compare(
    photos: Sequence[Photo], pixels: Pixels, kinds: Sequence[str], runs: Path, out: Path
) -> dict[str, Any]:
    known, check = of_split(photos, "train"), of_split(photos, "validation")
    usual = usual_kinds(known)
    done = finished(runs)
    maps = {"simple method": maps_for(simple_method, check, pixels)}
    limits = {"simple method": choose_marking(check, maps["simple method"])[0]}
    versions = {
        "simple method": scored(check, maps["simple method"], kinds, limits["simple method"])
    }

    for plan in (p for p in done if not p.without_factory):
        finder = load_finder(runs / plan.name / "best.pt", len(kinds))
        name, made = plan.name, maps_for(functools.partial(maps_of, finder), check, pixels)
        maps[name], limits[name] = made, choose_marking(check, made)[0]
        versions[name] = scored(check, made, kinds, limits[name]) | {
            "plain_cloth": names_on_plain_cloth(check, made, kinds),
            "after_moving": names_after_moving(finder, check, pixels, kinds, usual),
        }
        log.info("%s: balance %.3f", name, versions[name]["balance"])

    # Decided before any result was known: the app gets the version trained with moved faults that
    # has the best balance on the validation photos.
    best = max((n for n in versions if n.startswith("moved")), key=lambda n: versions[n]["balance"])
    scores = score_all(check, maps[best], kinds, limits[best])
    name_from, tried = choose_name_limit(scores)
    result = {
        "photos": len(check),
        "versions": versions,
        "chosen": {
            "version": best,
            "marking": asdict(limits[best]),
            "name_from": name_from,
            "name_limits_tried": tried,
            "by_kind": by_kind(scores),
        },
        "a_factory_it_never_saw": {},
    }
    for plan in (p for p in done if p.without_factory):
        finder = load_finder(runs / plan.name / "best.pt", len(kinds))
        made = maps_for(functools.partial(maps_of, finder), check, pixels)
        here = [i for i, p in enumerate(check) if p.factory == plan.without_factory]
        elsewhere = [i for i, p in enumerate(check) if p.factory != plan.without_factory]

        def on_this_factory(each: Sequence[Maps], limit: Marking, rows: Sequence[int] = here):
            return scored([check[i] for i in rows], [each[i] for i in rows], kinds, limit)

        # The limits are also chosen without the factory's photos.
        blind = {
            name: choose_marking([check[i] for i in elsewhere], [each[i] for i in elsewhere])[0]
            for name, each in (("simple", maps["simple method"]), ("finder", made))
        }
        result["a_factory_it_never_saw"][plan.without_factory] = {
            "photos": len(here),
            "simple method": on_this_factory(maps["simple method"], blind["simple"]),
            "never saw this factory": on_this_factory(made, blind["finder"]),
            "saw it (the chosen version)": on_this_factory(maps[best], limits[best]),
        }
    save_json(out / "validation.json", result)
    save_text(out / "validation.md", as_text(result))
    return result


def scored(
    photos: Sequence[Photo], maps: Sequence[Maps], kinds: Sequence[str], marking: Marking
) -> dict[str, Any]:
    scores = score_all(photos, maps, kinds, marking)
    return {**with_margins(scores), "marking": asdict(marking), "by_kind": by_kind(scores)}


def as_text(r: dict[str, Any]) -> str:
    versions = r["versions"]

    def cells(v: dict[str, Any]) -> list[str]:
        return [
            percent(v["found"]),
            percent(v["found_at_half"]),
            percent(v["marks_right"]),
            f"{v['false_alarms_per_photo']:.2f}",
            percent(v["fit"]),
            percent(v["named_right"]),
        ]

    head = [
        "Faults found",
        "Overlap of a half",
        "Marks right",
        "False alarms per photo",
        "Fit",
        "Names right",
    ]
    trained = {k: v for k, v in versions.items() if "plain_cloth" in v}
    chosen = r["chosen"]
    parts = [
        "# The fault finder on the validation photos",
        "Made by `fabric compare-finders`. The numbers are in validation.json. The version for the "
        "app and all limits were chosen on these photos, so the scores are slightly flattering. "
        "The honest ones are in final_test.md.",
        table(["Version", *head], [[name, *cells(v)] for name, v in versions.items()]),
        "`moved`: half of the training examples have a fault from another factory put on their "
        "cloth. `plain`: trained on the photos as they are. The number is the random seed.",
        f"The app uses **{chosen['version']}**.",
        "## Does it read the fault or the factory?",
        table(
            [
                "Version",
                "Plain cloth named like the hidden fault",
                "Moved fault keeps its name",
                "Moved fault named after the cloth's factory",
            ],
            [
                [
                    name,
                    percent(v["plain_cloth"]["named_like_the_hidden_fault"]),
                    percent(v["after_moving"]["named_like_the_fault"]),
                    percent(v["after_moving"]["named_like_the_cloth"]),
                ]
                for name, v in trained.items()
            ],
        ),
        "Without any hint from the cloth, the first column would be about 11% (1 of 9).",
        "## A factory it never saw",
        table(
            ["Factory", "Photos", "Method", *head[:4]],
            [
                [factory, row["photos"], name, *cells(row[name])[:4]]
                for factory, row in r["a_factory_it_never_saw"].items()
                for name in (
                    "simple method",
                    "never saw this factory",
                    "saw it (the chosen version)",
                )
            ],
        ),
        "## When the app shows a name",
        table(
            ["Certainty from", "Names shown", "Shown names right"],
            [
                [
                    f"{t['name_from']:.2f}",
                    percent(t["names_shown"]),
                    percent(t["shown_names_right"]),
                ]
                for t in chosen["name_limits_tried"]
            ],
        ),
        f"Chosen: {chosen['name_from']:.2f}. Below it the app says that it isn't sure.",
        "## Every kind of fault (chosen version)",
        table(
            ["Fault", "Faults", "Found", "Names right"],
            [
                [k, v["faults"], percent(v["found"]), percent(v["named_right"])]
                for k, v in chosen["by_kind"].items()
            ],
        ),
    ]
    return "\n\n".join(parts)
