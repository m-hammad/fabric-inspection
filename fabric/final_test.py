"""The one use of the test photos.

Everything was chosen on training and validation photos: the models, their limits, the kinds of
examples. This command then scores the finished models once, exactly as the app and the phone page
run them, and refuses to run a second time. Two sets of photos are used:

- the test photos of the main set: the same four factories, but photos that nobody looked at;
- the second photo set: other factories, other cloth, another camera, and 802 photos of cloth
  without any fault.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from fabric.comparing import Marking, Method, Pixels, score, with_margins
from fabric.data.photos import Photo
from fabric.reporting import code_version, percent, save_json, save_text, table
from fabric.scoring import PhotoScore, by_kind

log = logging.getLogger(__name__)


class AlreadyUsed(RuntimeError):
    """The test photos have been used."""


def run(
    methods: dict[str, tuple[Method, Marking, float]],
    ours: Sequence[Photo],
    second: Sequence[Photo],
    pixels: Pixels,
    second_pixels: Pixels,
    kinds: Sequence[str],
    out: Path,
) -> dict[str, Any]:
    """Each method comes with its marking limits and the certainty from which it shows a name."""
    file = out / "final_test.json"
    if file.exists():
        raise AlreadyUsed(
            f"The test photos were used already: see {file}. Using them again to choose or improve "
            "something would make them ordinary validation photos."
        )
    result: dict[str, Any] = {"code": code_version(), "ours": {}, "second_set": {}}
    result["photos"] = {"ours": len(ours), "second_set": len(second)}
    for name, (method, marking, name_from) in methods.items():
        for key, photos, load in (
            ("ours", ours, pixels),
            ("second_set", second, second_pixels),
        ):
            scores = [score(p, method(load(p)), kinds, marking) for p in photos]
            result[key][name] = {
                **with_margins(scores),
                **shown_names(scores, name_from, kinds),
                "by_kind": by_kind(scores),
            }
            log.info("%s, %s: done", name, key)
    save_json(file, result)
    save_text(out / "final_test.md", as_text(result))
    return result


def shown_names(
    scores: Sequence[PhotoScore], name_from: float, kinds: Sequence[str]
) -> dict[str, float | None]:
    """The app shows a name only from a certain certainty on; how often is that name right?

    Only faults with a name the model could know: the second set also has two other kinds."""
    given = [
        (kind == name, certainty >= name_from)
        for s in scores
        for kind, name, certainty in zip(s.kinds, s.named, s.name_certainty, strict=True)
        if name is not None and kind in kinds
    ]
    shown = [right for right, sure in given if sure]
    return {
        "found_faults_it_could_name": len(given),
        "names_shown": len(shown) / len(given) if given else None,
        "shown_names_right": sum(shown) / len(shown) if shown else None,
    }


def as_text(r: dict[str, Any]) -> str:
    def with_range(v: dict[str, Any], measure: str) -> str:
        if v[measure] is None:
            return "-"
        low, high = v[f"{measure}_margin"]
        return f"{percent(v[measure])} ({percent(low)} to {percent(high)})"

    def rows(part: dict[str, Any], measures: Sequence[str]) -> list[list[str]]:
        return [[name, *(with_range(v, m) for m in measures)] for name, v in part.items()]

    ours, second = r["ours"], r["second_set"]
    named = [
        [name, percent(v["names_shown"]), percent(v["shown_names_right"])]
        for name, v in ours.items()
        if v["names_shown"] is not None
    ]
    finder = next(iter(v for name, v in ours.items() if v["named_right"] is not None))
    return "\n\n".join(
        [
            "# The final test",
            "Made by `fabric final-test`, which runs only once. The numbers are in "
            "final_test.json. In brackets: the margin of error (95 of 100 redraws of the photos).",
            f"## {r['photos']['ours']} test photos from the same four factories",
            table(
                ["Method", "Faults found", "Overlap of a half", "Marks right", "Names right"],
                rows(ours, ("found", "found_at_half", "marks_right", "named_right")),
            ),
            table(["When it is sure enough to show a name", "Names shown", "Right"], named),
            "## Every kind of fault (the PyTorch finder)",
            table(
                ["Fault", "Faults", "Found", "Names right"],
                [
                    [k, v["faults"], percent(v["found"]), percent(v["named_right"])]
                    for k, v in finder["by_kind"].items()
                ],
            ),
            f"## {r['photos']['second_set']} photos from the second set",
            table(
                ["Method", "Faults found", "Marks right", "Cloth without a fault left unmarked"],
                rows(second, ("found", "marks_right", "quiet_when_clean")),
            ),
        ]
    )
