"""Runs the finder over whole photos."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import asdict

import numpy as np
import torch

from fabric.comparing import Maps, choose_marking, score_all
from fabric.data.photos import Photo
from fabric.finder.crops import STRIDE
from fabric.finder.model import FaultFinder
from fabric.pixels import pad
from fabric.scoring import summarize


@torch.inference_mode()
def maps_of(finder: FaultFinder, photo: np.ndarray) -> Maps:
    """photo: height x width x RGB, already scaled."""
    finder.eval()
    on = next(finder.parameters()).device
    height, width = photo.shape[:2]
    batch = torch.from_numpy(pad(np.asarray(photo), 32)[None]).permute(0, 3, 1, 2)
    where, what = finder(batch.to(on, torch.float32, memory_format=torch.channels_last))
    up = {"scale_factor": float(STRIDE), "mode": "bilinear", "align_corners": False}
    fault = torch.sigmoid(torch.nn.functional.interpolate(where, **up))[0, 0]
    names = torch.softmax(what, dim=1)[0]
    return Maps(fault[:height, :width].cpu().numpy(), names.cpu().numpy(), STRIDE)


def check_up(
    finder: FaultFinder,
    photos: Sequence[Photo],
    pixels: Callable[[Photo], np.ndarray],
    kinds: Sequence[str],
) -> dict[str, float | None]:
    """How good is this version, with the limits that suit it best?

    With the same limits for every version, the comparison would mostly show which one's
    certainties happen to fit them.
    """
    maps = [maps_of(finder, pixels(p)).compact() for p in photos]
    marking, _ = choose_marking(photos, maps)
    return summarize(score_all(photos, maps, kinds, marking)) | asdict(marking)
