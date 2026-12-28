"""Phase 4's comparison: how much does the small model lose, and what does it save?"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from fabric.comparing import (
    Maps,
    Marking,
    Method,
    Pixels,
    choose_marking,
    choose_name_limit,
    score_all,
    with_margins,
)
from fabric.data.photos import Photo
from fabric.phone.look import PhoneModel
from fabric.reporting import percent, save_json, save_text, table, typical_time


def compare(
    files: dict[str, Path],
    finder: tuple[Method, Marking, Path] | None,
    photos: Sequence[Photo],
    pixels: Pixels,
    kinds: Sequence[str],
) -> dict[str, dict[str, Any]]:
    """All on the validation photos. Every phone model gets its own limits, like the finder."""
    sample = [np.array(pixels(p)) for p in photos[:12]]
    result: dict[str, dict[str, Any]] = {}
    if finder is not None:
        look, marking, file = finder
        scores = score_all(photos, [look(np.asarray(pixels(p))) for p in photos], kinds, marking)
        result["PyTorch finder"] = {
            **with_margins(scores),
            "marking": asdict(marking),
            "megabytes": file.stat().st_size / 1e6,
            "milliseconds": typical_time(look, sample),
        }
    for name, path in files.items():
        model = PhoneModel(path)
        maps: list[Maps] = [model.maps(pixels(p)) for p in photos]
        marking, _ = choose_marking(photos, maps)
        scores = score_all(photos, maps, kinds, marking)
        name_from, tried = choose_name_limit(scores)
        result[name] = {
            **with_margins(scores),
            "marking": asdict(marking),
            "name_from": name_from,
            "name_limits_tried": tried,
            "megabytes": path.stat().st_size / 1e6,
            "milliseconds": typical_time(model.maps, sample),
            "side": model.side,
        }
    return result


def save(result: dict[str, Any], out: Path) -> None:
    save_json(out / "phone.json", result)
    rows = [
        [
            name,
            f"{v['megabytes']:.2f}",
            f"{v['milliseconds']:.0f}",
            percent(v["found"]),
            percent(v["marks_right"]),
            f"{v['balance']:.2f} ({v['balance_margin'][0]:.2f} to {v['balance_margin'][1]:.2f})",
            percent(v["named_right"]),
        ]
        for name, v in result["models"].items()
    ]
    head = ["Model", "MB", "ms per photo", "Faults found", "Marks right", "Balance", "Names right"]
    save_text(
        out / "phone.md",
        "\n\n".join(
            [
                "# The phone model",
                "Made by `fabric compare-phones`. The numbers are in phone.json. All scores are "
                f"on the {result['photos']} validation photos; the times are from one laptop with "
                "2 threads, not from a phone.",
                table(head, rows),
                "`helped`: also learned from the PyTorch finder's answers. `alone`: only from the "
                "labels. The number is the side of the square that the photo is squeezed into.",
                f"The phone page uses **{result['chosen']}**: the fastest version whose balance is "
                f"at most {result['close_enough']} below the best one.",
            ]
        ),
    )
