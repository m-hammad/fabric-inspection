"""The training loop. It can be stopped at any moment and continued later with the same command.

One run is described by a `Plan`. Everything a run writes is in runs/<name>/: `last.pt` (to
continue), `best.pt` (the best version so far, by the validation photos) and `history.json`.
"""

from __future__ import annotations

import json
import logging
import math
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from fabric.data.photos import Photo
from fabric.finder.crops import CropMaker, Example
from fabric.finder.evaluate import check_up
from fabric.finder.model import FaultFinder
from fabric.polite import lower_priority

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Plan:
    name: str
    seed: int = 0
    steps: int = 1800
    batch: int = 8
    moved: float = 0.5  # share of examples with a fault from another factory
    without_factory: str | None = None  # for the hardest test: a factory it never sees
    rate: float = 1e-3  # learning rate of the new half; the pretrained half gets a fifth
    check_every: int = 300
    corrections: int = 0  # how many corrected photos from the app were added


def device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def to_batch(examples: Sequence[Example], where: torch.device) -> dict[str, torch.Tensor]:
    photo = torch.from_numpy(np.stack([e.photo for e in examples])).permute(0, 3, 1, 2)
    maps = {
        name: torch.from_numpy(np.stack([getattr(e, name) for e in examples])).to(where)
        for name in ("cover", "kind", "share", "inside")
    }
    photo = photo.contiguous(memory_format=torch.channels_last).to(where, torch.float32)
    return {"photo": photo, **maps}


def losses(
    where: torch.Tensor, what: torch.Tensor, batch: dict[str, torch.Tensor]
) -> dict[str, torch.Tensor]:
    """How wrong the answers are; training makes the sum smaller.

    place: right or wrong for every cell of the photo, fault and plain cloth alike.
    overlap: compares the marked with the labelled area (Dice), so that a small fault counts as
        much as a large one, and marks on plain cloth are punished.
    name: only inside faults. Every fault counts the same, whatever its size.
    """
    score, cover, inside = where[:, 0], batch["cover"], batch["inside"]
    place = F.binary_cross_entropy_with_logits(score, cover, weight=inside, reduction="sum")
    marked = torch.sigmoid(score) * inside
    both = (marked * cover).sum((1, 2))
    overlap = 1 - (2 * both + 1) / (marked.sum((1, 2)) + cover.sum((1, 2)) + 1)
    wrong_name = F.cross_entropy(what, batch["kind"], reduction="none") * batch["share"]
    return {
        "place": 5 * place / inside.sum(),
        "overlap": overlap.mean(),
        "name": wrong_name.sum() / batch["share"].sum().clamp(min=1),
    }


def train(
    plan: Plan,
    photos: Sequence[Photo],
    pixels: Callable[[Photo], np.ndarray],
    kinds: Sequence[str],
    runs: Path,
    *,
    pretrained: bool = True,
    stop_after: int | None = None,
) -> Path:
    """Trains until plan.steps (or stops after `stop_after` more steps). Returns best.pt."""
    lower_priority()
    folder = runs / plan.name
    folder.mkdir(parents=True, exist_ok=True)
    on = device()
    torch.manual_seed(plan.seed)
    finder = FaultFinder(len(kinds), pretrained=pretrained)
    finder = finder.to(on, memory_format=torch.channels_last)
    first = [p for half in finder.first_half() for p in half.parameters() if p.requires_grad]
    known = {id(p) for half in finder.first_half() for p in half.parameters()}
    second = [p for p in finder.parameters() if id(p) not in known]
    optimizer = torch.optim.AdamW(
        [{"params": first, "lr": plan.rate / 5}, {"params": second, "lr": plan.rate}],
        weight_decay=0.01,
    )
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: pace(step, plan.steps))

    step, best, history = 0, -1.0, []
    running: dict[str, float] = {}  # the losses since the last check, and how many steps
    counted = 0
    if (folder / "last.pt").is_file():
        saved = torch.load(folder / "last.pt", map_location=on, weights_only=True)
        if Plan(**saved["plan"]) != plan:
            raise ValueError(f"{folder} holds a run with other settings. Choose another name.")
        finder.load_state_dict(saved["finder"])
        optimizer.load_state_dict(saved["optimizer"])
        schedule.load_state_dict(saved["schedule"])
        step, best, history = saved["step"], saved["best"], saved["history"]
        running, counted = saved.get("running", {}), saved.get("counted", 0)
        log.info("%s: continuing at step %d of %d", plan.name, step, plan.steps)

    allowed = [p for p in photos if p.factory != plan.without_factory]
    maker = CropMaker([p for p in allowed if p.split == "train"], pixels, kinds, moved=plan.moved)
    check = one_per_group([p for p in allowed if p.split == "validation"], 110)
    last = plan.steps if stop_after is None else min(plan.steps, step + stop_after)
    started = time.perf_counter()

    def examples(step: int) -> list[Example]:
        # The random numbers depend only on the seed and the step, so a run that was stopped and
        # continued sees exactly the examples it would have seen without the break.
        rng = np.random.default_rng([plan.seed, step])
        return [maker.make(rng) for _ in range(plan.batch)]

    helper = ThreadPoolExecutor(1)  # makes the next examples while the network learns
    upcoming = helper.submit(examples, step)
    while step < last:
        batch = to_batch(upcoming.result(), on)
        upcoming = helper.submit(examples, step + 1)
        finder.train()
        parts = losses(*finder(batch["photo"]), batch)
        optimizer.zero_grad()
        sum(parts.values()).backward()
        torch.nn.utils.clip_grad_norm_(finder.parameters(), 5.0)
        optimizer.step()
        schedule.step()
        step += 1
        counted += 1
        for name, value in parts.items():
            running[name] = running.get(name, 0.0) + value.item()

        if step % plan.check_every == 0 or step == plan.steps:
            scores = check_up(finder, check, pixels, kinds)
            since = time.perf_counter() - started
            row = {"step": step, **{k: round(v / counted, 4) for k, v in running.items()}}
            row |= {k: scores[k] for k in ("found", "marks_right", "balance", "named_right")}
            history.append(row)
            log.info("%s %s (%.0f s)", plan.name, row, since)
            running, counted = {}, 0
            if (scores["balance"] or 0.0) > best:
                best = scores["balance"] or 0.0
                save({"finder": finder.state_dict(), "plan": asdict(plan)}, folder / "best.pt")
        if step % 100 == 0 or step == last:
            state = {
                "plan": asdict(plan),
                "finder": finder.state_dict(),
                "optimizer": optimizer.state_dict(),
                "schedule": schedule.state_dict(),
                "step": step,
                "best": best,
                "history": history,
                "running": running,
                "counted": counted,
            }
            save(state, folder / "last.pt")
            text = json.dumps({"plan": asdict(plan), "history": history}, indent=2) + "\n"
            (folder / "history.json").write_bytes(text.encode())
    helper.shutdown(cancel_futures=True)
    return folder / "best.pt"


def pace(step: int, steps: int) -> float:
    """The learning rate over time: a short warm-up, then slowly down to almost nothing."""
    warm_up = max(1, steps // 20)
    if step < warm_up:
        return (step + 1) / warm_up
    done = (step - warm_up) / max(1, steps - warm_up)
    return 0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * min(1.0, done)))


def one_per_group(photos: Sequence[Photo], most: int) -> list[Photo]:
    """A smaller, fixed set for looking at progress, without near-identical photos."""
    single = list({p.group: p for p in reversed(photos)}.values())
    order = np.random.default_rng(0).permutation(len(single))[:most]
    return [single[i] for i in sorted(order)]


def save(state: dict, file: Path) -> None:
    """Writes next to the file first: stopping at a bad moment can't destroy the last version."""
    part = file.with_suffix(".part")
    torch.save(state, part)
    part.replace(file)


def load_finder(file: Path, kinds: int) -> FaultFinder:
    finder = FaultFinder(kinds, pretrained=False)
    finder.load_state_dict(torch.load(file, map_location="cpu", weights_only=True)["finder"])
    return finder.eval().to(memory_format=torch.channels_last)
