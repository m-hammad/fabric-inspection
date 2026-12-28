"""Trains the small model, with or without the finder's help.

The examples are the finder's own (fabric/finder/crops.py), only smaller, and stretched a little,
because the phone page squashes every photo into a square. With help, the small model doesn't only
learn the label ("rectangle, slub") but also what the finder answers for the same picture: which
parts of the rectangle really look like the fault, and which other names came close. Whether this
helps is measured, not assumed: see reports/phase4/.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import cv2
import keras
import numpy as np
from keras import ops

from fabric.comparing import Maps
from fabric.data.photos import Photo
from fabric.finder.crops import CELLS as THEIR_CELLS
from fabric.finder.crops import CropMaker, Example
from fabric.phone.model import STRIDE, phone_model
from fabric.polite import lower_priority

log = logging.getLogger(__name__)
SIDE = 240  # pixels of a training example: three quarters of the finder's
CELLS = SIDE // STRIDE


@dataclass(frozen=True)
class PhonePlan:
    name: str
    helped: bool  # does it also learn from the finder's answers?
    seed: int = 0
    rounds: int = 20
    steps: int = 150  # per round
    batch: int = 16
    rate: float = 2e-3


class Examples(keras.utils.PyDataset):
    """Makes the examples while the model trains. They depend only on the seed, the round and the
    number, so both versions learn from the same pictures, also after a break."""

    def __init__(
        self,
        maker: CropMaker,
        plan: PhonePlan,
        kinds: int,
        helper: Callable[[np.ndarray], Maps] | None,
    ) -> None:
        super().__init__(workers=2, use_multiprocessing=False, max_queue_size=4)
        self.maker, self.plan, self.kinds, self.helper = maker, plan, kinds, helper
        self.round = 0  # set by the training at the start of each round

    def __len__(self) -> int:
        return self.plan.steps

    def __getitem__(self, index: int) -> tuple[np.ndarray, np.ndarray]:
        rng = np.random.default_rng([self.plan.seed, self.round, index])
        made = [self.one(self.maker.make(rng), rng) for _ in range(self.plan.batch)]
        return np.stack([x for x, _ in made]), np.stack([y for _, y in made])

    def one(self, example: Example, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        """The photo, and one stack of maps in the order that `loss` expects."""
        # A part of the example with its own width and height, squeezed into a square.
        high, wide = rng.integers(int(0.65 * THEIR_CELLS), THEIR_CELLS + 1, 2)
        top, left = rng.integers(0, THEIR_CELLS - high + 1), rng.integers(0, THEIR_CELLS - wide + 1)
        kind = np.eye(self.kinds, dtype=np.float32)[example.kind]
        maps = [example.inside, example.cover, example.share, *np.moveaxis(kind, 2, 0)]
        if self.helper is None:
            maps += [np.zeros_like(example.cover)] * (1 + self.kinds)
        else:
            answer = self.helper(example.photo)
            maps += [answer.fault, *answer.full_names()]

        def part(picture: np.ndarray, side: int) -> np.ndarray:
            size = len(picture) // THEIR_CELLS  # pixels per cell: 1 for labels, 4 for the photo
            rows = slice(size * top, size * (top + high))
            columns = slice(size * left, size * (left + wide))
            return cv2.resize(picture[rows, columns], (side, side), interpolation=cv2.INTER_AREA)

        cells = np.stack([part(m, CELLS) for m in maps], axis=2)
        return part(example.photo, SIDE).astype(np.float32), cells.astype(np.float32)


def loss(helped: bool, kinds: int) -> Callable:
    """The finder's three losses (see fabric/finder/train.py), and with help the same two questions
    again with the finder's answers in place of the label."""

    def wrong(truth, answer):
        inside, cover, share = truth[..., 0], truth[..., 1], truth[..., 2]
        kind, their_fault = truth[..., 3 : 3 + kinds], truth[..., 3 + kinds]
        their_names = truth[..., 4 + kinds :]
        fault = ops.clip(answer[..., 0], 1e-5, 1 - 1e-5)
        names = ops.log(ops.clip(answer[..., 1:], 1e-5, 1.0))

        def place(target):
            each = target * ops.log(fault) + (1 - target) * ops.log(1 - fault)
            return -5 * ops.sum(each * inside) / ops.sum(inside)

        def name(target, weight):
            return -ops.sum(ops.sum(target * names, -1) * weight) / ops.maximum(
                ops.sum(weight), 1.0
            )

        marked = fault * inside
        both = ops.sum(marked * cover, (1, 2))
        total = ops.sum(marked, (1, 2)) + ops.sum(cover, (1, 2))
        result = place(cover) + ops.mean(1 - (2 * both + 1) / (total + 1)) + name(kind, share)
        if helped:
            # Names count where the finder sees a fault.
            result += place(their_fault) + name(their_names, their_fault * inside)
        return result

    return wrong


def train(
    plan: PhonePlan,
    photos: Sequence[Photo],
    pixels: Callable[[Photo], np.ndarray],
    kinds: Sequence[str],
    helper: Callable[[np.ndarray], Maps] | None,
    runs: Path,
    *,
    pretrained: bool = True,
) -> Path:
    """Returns the file with the trained weights. A stopped run continues with the last round."""
    lower_priority()
    folder = runs / plan.name
    done = folder / "phone.weights.h5"
    if done.is_file():
        log.info("%s is trained already", plan.name)
        return done
    folder.mkdir(parents=True, exist_ok=True)
    keras.utils.set_random_seed(plan.seed)
    total = plan.rounds * plan.steps
    model = phone_model(len(kinds), SIDE, pretrained=pretrained)
    model.compile(
        optimizer=keras.optimizers.AdamW(
            keras.optimizers.schedules.CosineDecay(
                plan.rate / 20, total, alpha=0.01, warmup_target=plan.rate, warmup_steps=total // 20
            ),
            weight_decay=0.01,
            clipnorm=5.0,
        ),
        loss=loss(plan.helped, len(kinds)),
        # By default Keras also compiles the network for the processor (XLA). On this laptop that
        # makes every step much slower.
        jit_compile=False,
    )
    maker = CropMaker([p for p in photos if p.split == "train"], pixels, kinds)
    examples = Examples(maker, plan, len(kinds), helper if plan.helped else None)
    model.fit(
        examples,
        epochs=plan.rounds,
        verbose=2,
        callbacks=[
            keras.callbacks.BackupAndRestore(str(folder / "backup"), delete_checkpoint=False),
            keras.callbacks.LambdaCallback(
                on_epoch_begin=lambda number, _: setattr(examples, "round", number)
            ),
            keras.callbacks.CSVLogger(str(folder / "history.csv"), append=True),
        ],
    )
    part = folder / "part.weights.h5"
    model.save_weights(part)
    os.replace(part, done)
    return done


def load(file: Path, kinds: int, side: int) -> keras.Model:
    """The trained model for whole photos of side x side pixels."""
    model = phone_model(kinds, side, pretrained=False)
    model.load_weights(file)
    model.trainable = False
    return model
