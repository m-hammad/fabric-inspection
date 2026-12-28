"""The kinds of fault, from config/faults.yaml: how each is shown and what work it leads to."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import yaml

from fabric.config import PROJECT_ROOT


@dataclass(frozen=True)
class FaultKind:
    name: str  # as in the photo set
    label: str  # as shown to people
    looks_like: str
    work: str  # what the menders usually do


@lru_cache
def fault_kinds() -> dict[str, FaultKind]:
    rows = yaml.safe_load((PROJECT_ROOT / "config" / "faults.yaml").read_text(encoding="utf-8"))
    return {name: FaultKind(name, **row) for name, row in rows["faults"].items()}


def label(name: str | None) -> str:
    return fault_kinds()[name].label if name in fault_kinds() else (name or "Not sure")
