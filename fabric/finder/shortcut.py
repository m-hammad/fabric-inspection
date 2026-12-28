"""Phase 2: can a model name the fault without looking at it?

An ordinary classifier sees the whole photo and names the fault. Then it gets the same photos again
with the fault covered by plain cloth from the same photo. A second classifier is trained and
tested only on pieces of plain cloth: it never sees a fault at all. Whatever these two still get
right can't come from the fault. It comes from the cloth, the lamp and the phone, which differ from
factory to factory.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import MobileNet_V2_Weights, mobilenet_v2

from fabric.data.photos import Photo, of_split
from fabric.finder.model import MEAN, SPREAD
from fabric.finder.train import device, pace
from fabric.polite import lower_priority
from fabric.reporting import percent, save_json, save_text, table
from fabric.scoring import share_right

log = logging.getLogger(__name__)
SIDE = 256
View = Callable[[np.ndarray, Photo, np.random.Generator], np.ndarray | None]


# --- Three ways to look at a photo ----------------------------------------------------------------


def boxes_of(photo: Photo, shape: tuple[int, ...], margin: float = 0.02) -> list[list[int]]:
    """Left, top, right and bottom around each fault, in pixels, with a little room."""
    height, width = shape[:2]
    room = margin * max(height, width)
    size = np.array([width, height])
    boxes = []
    for fault in photo.faults:
        low = np.maximum(np.floor(fault.outline.min(0) * size - room), 0).astype(int)
        high = np.minimum(np.ceil(fault.outline.max(0) * size + room), size).astype(int)
        boxes.append([*low, *high])
    return boxes


def whole(pixels: np.ndarray, photo: Photo, rng: np.random.Generator) -> np.ndarray:
    return cv2.resize(np.asarray(pixels), (SIDE, SIDE), interpolation=cv2.INTER_AREA)


def covered(pixels: np.ndarray, photo: Photo, rng: np.random.Generator) -> np.ndarray | None:
    """The whole photo, with every fault hidden under plain cloth from the same photo."""
    result = np.array(pixels, np.float32)
    faulty = np.zeros(pixels.shape[:2], bool)
    boxes = boxes_of(photo, pixels.shape)
    for left, top, right, bottom in boxes:
        faulty[top:bottom, left:right] = True
    for left, top, right, bottom in boxes:
        patch = plain_patch(result, faulty, bottom - top, right - left, (top, left))
        if patch is None:
            return None  # the fault covers so much that there is no cloth to cover it with
        # The patch fades in, so that no sharp edge tells where the fault was.
        soft = np.zeros(pixels.shape[:2], np.float32)
        soft[top:bottom, left:right] = 1
        soft = (cv2.GaussianBlur(soft, (0, 0), 3) * 2 - 1).clip(0, 1)[..., None]
        under = result.copy()
        under[top:bottom, left:right] = patch
        result = result * (1 - soft) + under * soft
    return whole(result.clip(0, 255).astype(np.uint8), photo, rng)


def plain_patch(
    pixels, faulty, height: int, width: int, near: tuple[int, int]
) -> np.ndarray | None:
    """A piece of plain cloth of this size, as close to the place as possible (similar light)."""
    rows = range(0, pixels.shape[0] - height + 1, 8)
    columns = range(0, pixels.shape[1] - width + 1, 8)
    summed = cv2.integral(faulty.astype(np.uint8))
    free = [
        (abs(y - near[0]) + abs(x - near[1]), y, x)
        for y in rows
        for x in columns
        if summed[y + height, x + width]
        - summed[y, x + width]
        - summed[y + height, x]
        + summed[y, x]
        == 0
    ]
    if not free:
        return None
    _, y, x = min(free)
    return pixels[y : y + height, x : x + width].copy()


def only_cloth(pixels: np.ndarray, photo: Photo, rng: np.random.Generator) -> np.ndarray | None:
    """A random square of the photo without any fault."""
    faulty = np.zeros(pixels.shape[:2], np.uint8)
    for left, top, right, bottom in boxes_of(photo, pixels.shape):
        faulty[top:bottom, left:right] = 1
    height, width = faulty.shape
    for _ in range(200):
        side = int(rng.uniform(0.25, 0.5) * min(height, width))
        y, x = rng.integers(0, height - side + 1), rng.integers(0, width - side + 1)
        if not faulty[y : y + side, x : x + side].any():
            square = np.asarray(pixels[y : y + side, x : x + side])
            return cv2.resize(square, (SIDE, SIDE), interpolation=cv2.INTER_AREA)
    return None


# --- An ordinary classifier -----------------------------------------------------------------------


class Classifier(nn.Module):
    def __init__(self, kinds: int, *, pretrained: bool = True) -> None:
        super().__init__()
        weights = MobileNet_V2_Weights.IMAGENET1K_V2 if pretrained else None
        self.features = mobilenet_v2(weights=weights).features
        self.name = nn.Linear(1280, kinds)
        self.register_buffer("mean", torch.tensor(MEAN).view(1, 3, 1, 1) * 255)
        self.register_buffer("spread", torch.tensor(SPREAD).view(1, 3, 1, 1) * 255)

    def forward(self, photo: torch.Tensor) -> torch.Tensor:
        seen = self.features((photo - self.mean) / self.spread).mean((2, 3))
        return self.name(F.dropout(seen, 0.2, self.training))


def to_input(views: Sequence[np.ndarray], on: torch.device) -> torch.Tensor:
    photo = torch.from_numpy(np.ascontiguousarray(np.stack(views))).permute(0, 3, 1, 2)
    return photo.contiguous(memory_format=torch.channels_last).to(on, torch.float32)


def train_classifier(
    photos: Sequence[Photo],
    pixels: Callable[[Photo], np.ndarray],
    kinds: Sequence[str],
    view: View,
    *,
    steps: int = 450,
    batch: int = 16,
    seed: int = 0,
    pretrained: bool = True,
) -> Classifier:
    lower_priority()
    on = device()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = Classifier(len(kinds), pretrained=pretrained).to(on, memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=0.05)
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: pace(step, steps))
    model.train()
    for step in range(steps):
        views, names = [], []
        while len(views) < batch:
            photo = photos[rng.integers(len(photos))]
            seen = view(pixels(photo), photo, rng)
            if seen is not None:
                views.append(shaken(seen, rng))
                names.append(kinds.index(photo.kinds[0]))
        loss = F.cross_entropy(model(to_input(views, on)), torch.tensor(names, device=on))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        schedule.step()
        if (step + 1) % 50 == 0:
            log.info("classifier step %d of %d, loss %.3f", step + 1, steps, loss.item())
    return model.eval()


def shaken(view: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """The usual small changes: mirrored, a little brighter or darker."""
    view = view[:: rng.choice([-1, 1]), :: rng.choice([-1, 1])]
    return (view * rng.uniform(0.8, 1.2)).clip(0, 255).astype(np.uint8)


@torch.inference_mode()
def right_answers(
    model: Classifier,
    photos: Sequence[Photo],
    pixels: Callable[[Photo], np.ndarray],
    kinds: Sequence[str],
    view: View,
) -> dict[str, bool]:
    """For each photo that has this view: was the fault named right?"""
    rng = np.random.default_rng(0)
    on = next(model.parameters()).device
    result = {}
    for photo in photos:
        seen = view(pixels(photo), photo, rng)
        if seen is not None:
            answer = kinds[int(model(to_input([seen], on)).argmax())]
            result[photo.id] = answer == photo.kinds[0]
    return result


# --- The experiment -------------------------------------------------------------------------------


def run(
    photos: Sequence[Photo],
    pixels: Callable[[Photo], np.ndarray],
    kinds: Sequence[str],
    guesses: dict[str, dict[str, float]],
    out: Path,
) -> dict:
    single = [p for p in photos if len(p.kinds) == 1]
    train, check = of_split(single, "train"), of_split(single, "validation")
    sees_all = train_classifier(train, pixels, kinds, whole)
    sees_cloth = train_classifier(train, pixels, kinds, only_cloth)
    answers = {
        "whole photo": right_answers(sees_all, check, pixels, kinds, whole),
        "the same photos, fault covered": right_answers(sees_all, check, pixels, kinds, covered),
        "only plain cloth, never a fault": right_answers(
            sees_cloth, check, pixels, kinds, only_cloth
        ),
    }
    groups = {p.id: p.group for p in check}
    rows = {name: share_right(right, groups) for name, right in answers.items()}
    result = {
        "tested_on": f"{len(check)} validation photos with one kind of fault",
        "classifiers": rows,
        "guessing_without_looking": guesses,
        "answers": {
            name: {k: bool(v) for k, v in right.items()} for name, right in answers.items()
        },
    }
    save_json(out / "cheating.json", result)
    save_text(out / "cheating.md", as_text(result))
    return result


def as_text(r: dict) -> str:
    rows = [
        [name, percent(v["right"]), f"{percent(v['low'])} to {percent(v['high'])}", v["photos"]]
        for name, v in r["classifiers"].items()
    ]
    rows += [
        [f"no picture at all: {name}", percent(v["right"]), "-", v["photos"]]
        for name, v in r["guessing_without_looking"].items()
    ]
    return "\n\n".join(
        [
            "# Can a model cheat?",
            "Made by `fabric cheat-test`. The numbers are in cheating.json.",
            f"Tested on {r['tested_on']}. Nine kinds are possible.",
            table(["What the model sees", "Fault named right", "Margin of error", "Photos"], rows),
        ]
    )
