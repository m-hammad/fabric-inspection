"""Writing results under reports/. Every number in the README comes from one of these files."""

from __future__ import annotations

import json
import shutil
import subprocess
import time
from collections.abc import Callable, Sequence
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np

from fabric.config import PROJECT_ROOT


def save_json(path: Path, data: dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps({"made_on": date.today().isoformat(), **tidy(data)}, indent=2)
    path.write_bytes((text + "\n").encode())
    return path


def tidy(value: Any) -> Any:
    """Four decimals are plenty (two digits for tiny numbers, so that they don't turn into 0), and
    numpy's numbers become ordinary ones."""
    if isinstance(value, dict):
        return {str(k): tidy(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [tidy(v) for v in value]
    if isinstance(value, np.generic):
        value = value.item()
    if not isinstance(value, float):
        return value
    return round(value, 4) if abs(value) >= 0.001 else float(f"{value:.2g}")


def percent(value: float | None) -> str:
    return "-" if value is None else f"{100 * value:.0f}%"


def table(headers: list[str], rows: list[list[Any]]) -> str:
    """A Markdown table. Everything but the first column is aligned to the right."""
    lines = ["| " + " | ".join(headers) + " |"]
    lines.append("|" + "---|" + "---:|" * (len(headers) - 1))
    lines += ["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows]
    return "\n".join(lines)


def save_text(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes((text.rstrip() + "\n").encode())
    return path


def code_version() -> str:
    """The commit a result was made with, or "not committed"."""
    if not shutil.which("git"):
        return "unknown, Git isn't installed"
    command = ["git", "rev-parse", "--short", "HEAD"]
    done = subprocess.run(command, cwd=PROJECT_ROOT, capture_output=True, text=True, check=False)
    return done.stdout.strip() or "not committed"


def typical_time(method: Callable[[np.ndarray], object], photos: Sequence[np.ndarray]) -> float:
    """The median in milliseconds. The first photo only warms up and isn't counted."""
    times = []
    for photo in (photos[0], *photos):
        start = time.perf_counter()
        method(photo)
        times.append(1000 * (time.perf_counter() - start))
    return float(np.median(times[1:]))
