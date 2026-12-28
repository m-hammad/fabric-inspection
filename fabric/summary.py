"""Puts the results into README.md, docs/MODEL_CARD.md and the app's page about the model.

Nobody copies a number by hand. Everything between the marks <!-- results:NAME --> and
<!-- /results --> is written by `fabric summary` from the files under reports/, and CI fails when
the documents and the files no longer match.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

from fabric.config import PROJECT_ROOT
from fabric.faults import label
from fabric.reporting import percent, table

BLOCK = re.compile(r"(<!-- results:(\w+) -->\n).*?(<!-- /results -->)", re.S)
FINDER, PHONE = "PyTorch finder (app)", "TensorFlow model (phone)"
Report = dict[str, Any]


def with_margin(row: Report, measure: str) -> str:
    if row[measure] is None:  # a method that marked nothing has no right or wrong marks
        return "-"
    low, high = row[f"{measure}_margin"]
    return f"**{percent(row[measure])}** ({percent(low)} to {percent(high)})"


# --- One function per block -----------------------------------------------------------------------


def trap(r: Report) -> str:
    seen = {
        "whole photo": "The whole photo",
        "the same photos, fault covered": "The same photos with the fault covered by plain cloth",
        "only plain cloth, never a fault": "Only plain cloth, in training and in the test",
    }
    guess = r["guessing_without_looking"]
    rows = [
        [text, percent(v["right"]), f"{percent(v['low'])} to {percent(v['high'])}"]
        for name, text in seen.items()
        for v in [r["classifiers"][name]]
    ]
    rows += [
        [f"No picture at all, only {what}", percent(guess[name]["right"]), ""]
        for name, what in (
            ("from the factory", "the name of the factory"),
            ("always the most common kind", "the most common fault as the answer"),
        )
    ]
    return table(["What the model sees", "Fault named right", "Margin of error"], rows)


def moved(r: Report) -> str:
    """The versions trained with and without moved faults, averaged over their random seeds."""

    def average(name: str, value: Callable[[Report], float]) -> str:
        rows = [v for k, v in r["versions"].items() if re.fullmatch(rf"{name}-\d+", k)]
        return percent(sum(value(v) for v in rows) / len(rows)) if rows else "-"

    questions = {
        "Faults found": lambda v: v["found"],
        "Marks right": lambda v: v["marks_right"],
        "Names right": lambda v: v["named_right"],
        "Plain cloth is named like the fault elsewhere on the photo (11% would be chance)": (
            lambda v: v["plain_cloth"]["named_like_the_hidden_fault"]
        ),
        "A fault moved to another factory's cloth keeps its name": (
            lambda v: v["after_moving"]["named_like_the_fault"]
        ),
        "It is named after the cloth's factory instead": (
            lambda v: v["after_moving"]["named_like_the_cloth"]
        ),
    }
    return table(
        ["", "Trained on the photos as they are", "Trained with moved faults"],
        [[text, average("plain", q), average("moved", q)] for text, q in questions.items()],
    )


def unseen(r: Report) -> str:
    rows = []
    for factory, row in r["a_factory_it_never_saw"].items():
        without, seen = row["never saw this factory"], row["saw it (the chosen version)"]
        rows.append(
            [f"{factory} ({row['photos']} photos)", percent(row["simple method"]["found"])]
            + [percent(without["found"]), percent(seen["found"])]
            + [percent(without["marks_right"]), percent(seen["marks_right"])]
        )
    head = ["Factory", "Found: simple method", "Found: never saw it", "Found: saw it"]
    return table([*head, "Marks right: never saw it", "Marks right: saw it"], rows)


def final(r: Report) -> str:
    def rows(part: Report, more: str) -> list[list[str]]:
        return [
            [name, *(with_margin(v, m) for m in ("found", "found_at_half", "marks_right"))]
            + [with_margin(v, more) if v[more] is not None else "can't name faults"]
            for name, v in part.items()
        ]

    head = ["", "Faults found", "By the usual strict rule", "Marks that lie on a fault"]
    return "\n\n".join(
        [
            f"**{r['photos']['ours']} test photos from the same four factories:**",
            table([*head, "Names right"], rows(r["ours"], "named_right")),
            f"**{r['photos']['second_set']} photos from the second set, with other factories and "
            "other cloth:**",
            table(
                [*head, "Cloth without a fault left unmarked"],
                rows(r["second_set"], "quiet_when_clean"),
            ),
        ]
    )


def second(r: Report) -> str:
    """The second set's own kinds of fault. The ones in brackets were in no training photo."""
    big, small = (r["second_set"][name]["by_kind"] for name in (FINDER, PHONE))
    rows = []
    for kind in sorted(big, key=lambda k: -big[k]["faults"]):
        new = kind.startswith("(")
        name = kind.strip("()").capitalize() if new else label(kind)
        found = [percent(part[kind]["found"]) for part in (big, small)]
        rows.append([name, "no" if new else "yes", big[kind]["faults"], *found])
    head = [
        "Fault in the second set",
        "Known from training",
        "Faults",
        "App: found",
        "Phone: found",
    ]
    return table(head, rows)


def names(r: Report) -> str:
    return table(
        ["When it is sure enough to show a name", "Names shown", "Shown names right"],
        [
            [f"{name}, {where}", percent(v["names_shown"]), percent(v["shown_names_right"])]
            for part, where in (("ours", "the four factories"), ("second_set", "second set"))
            for name, v in r[part].items()
            if v["names_shown"] is not None
        ],
    )


def kinds(r: Report) -> str:
    big, small = r["ours"][FINDER]["by_kind"], r["ours"][PHONE]["by_kind"]
    return table(
        ["Fault", "In the test", "App: found", "App: named right", "Phone: found"]
        + ["Phone: named right"],
        [
            [label(k), big[k]["faults"]]
            + [percent(part[k][what]) for part in (big, small) for what in ("found", "named_right")]
            for k in big
        ],
    )


def phone(r: Report) -> str:
    models, chosen = r["models"], r["chosen"]
    size = chosen.split(", ")[1]
    helped, alone = f"phone-helped, {size}", f"phone-alone, {size}"
    shown = {
        "PyTorch finder, in the app": "PyTorch finder",
        "Phone model, learned from the labels and the finder": helped,
        "Phone model, learned from the labels only": alone,
        "The chosen phone model before shrinking to int8": f"{chosen}, before shrinking",
    }
    return table(
        ["", "Size", "Time per photo", "Faults found", "Marks right", "Names right"],
        [
            [text + (" (chosen)" if name == chosen else "")]
            + [f"{models[name]['megabytes']:.1f} MB", f"{models[name]['milliseconds']:.0f} ms"]
            + [percent(models[name][m]) for m in ("found", "marks_right", "named_right")]
            for text, name in shown.items()
        ],
    )


def own(r: Report) -> str:
    shown = {
        "faults_marked": "Photos with a fault: something is marked",
        "plain_cloth_left_alone": "Plain cloth: nothing is marked",
        "shown_names_right": "When the app shows a name: it is right",
    }
    return table(
        [f"{r['photos']} own photos", "Share", "Margin of error"],
        [
            [text, percent(r[k]["right"]), f"{percent(r[k]['low'])} to {percent(r[k]['high'])}"]
            for k, text in shown.items()
            if r[k]
        ],
    )


# Each block: the file it is made from, the command that makes that file, and the function.
BLOCKS: dict[str, tuple[str, str, Callable[[Report], str]]] = {
    "trap": ("phase2/cheating.json", "cheat-test", trap),
    "moved": ("phase3/validation.json", "compare-finders", moved),
    "unseen": ("phase3/validation.json", "compare-finders", unseen),
    "final": ("phase3/final_test.json", "final-test", final),
    "second": ("phase3/final_test.json", "final-test", second),
    "names": ("phase3/final_test.json", "final-test", names),
    "kinds": ("phase3/final_test.json", "final-test", kinds),
    "phone": ("phase4/phone.json", "compare-phones", phone),
    "own": ("phase6/own_photos.json", "own-photos", own),
}


# --- Writing --------------------------------------------------------------------------------------


def read(file: Path) -> Report | None:
    return json.loads(file.read_text(encoding="utf-8")) if file.is_file() else None


def block(name: str, reports: Path, to_root: str) -> str:
    file, command, make = BLOCKS[name]
    report = read(reports / file)
    if report is None:
        return f"_Not measured yet: `uv run fabric {command}`._"
    return f"{make(report)}\n\n<sub>From [{file}]({to_root}reports/{file}).</sub>"


def filled(text: str, reports: Path, to_root: str = "") -> str:
    return BLOCK.sub(lambda m: f"{m[1]}\n{block(m[2], reports, to_root)}\n\n{m[3]}", text)


def for_the_page(reports: Path) -> Report:
    """What the app's own page about the model needs."""
    test = read(reports / "phase3" / "final_test.json")
    if test is None:
        return {}
    wanted = ("found", "found_margin", "marks_right", "false_alarms_per_photo", "names_shown")
    wanted += ("shown_names_right", "quiet_when_clean")

    def short(row: Report) -> Report:
        return {k: row[k] for k in wanted if row.get(k) is not None}

    return {
        "photos": test["photos"],
        "ours": short(test["ours"][FINDER]),
        "simple": short(test["ours"]["simple method"]),
        "second_set": short(test["second_set"][FINDER]),
        "by_kind": test["ours"][FINDER]["by_kind"],
    }


def write(reports: Path, *, check: bool) -> list[str]:
    """Returns the documents that were out of date. With `check`, nothing is changed."""
    documents = {"README.md": "", "docs/MODEL_CARD.md": "../"}
    wanted = {
        PROJECT_ROOT / name: filled((PROJECT_ROOT / name).read_bytes().decode(), reports, to_root)
        for name, to_root in documents.items()
    }
    wanted[reports / "summary.json"] = json.dumps(for_the_page(reports), indent=2) + "\n"
    old = [
        path
        for path, text in wanted.items()
        if not path.is_file() or path.read_bytes().decode() != text
    ]
    if not check:
        for path in old:
            path.write_bytes(wanted[path].encode())
    return [path.relative_to(PROJECT_ROOT).as_posix() for path in old]
