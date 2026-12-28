"""Runs the finished phone model in Python, step by step like the phone page (look.js)."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from fabric.comparing import Maps


def squashed(photo: np.ndarray, side: int) -> np.ndarray:
    """The whole photo as a square. The page does the same: a fixed size keeps the model fast."""
    return cv2.resize(np.asarray(photo), (side, side), interpolation=cv2.INTER_AREA)


def as_maps(answer: np.ndarray) -> Maps:
    """answer: cells x cells x (1 + kinds)."""
    return Maps(answer[..., 0], np.moveaxis(answer[..., 1:], 2, 0))


class PhoneModel:
    def __init__(self, file: Path, threads: int = 2) -> None:
        from ai_edge_litert.interpreter import Interpreter

        self.interpreter = Interpreter(model_path=str(file), num_threads=threads)
        self.interpreter.allocate_tensors()
        (self.input,) = self.interpreter.get_input_details()
        (self.output,) = self.interpreter.get_output_details()
        self.side = int(self.input["shape"][1])

    def maps(self, photo: np.ndarray) -> Maps:
        batch = squashed(photo, self.side)[None].astype(np.float32)
        self.interpreter.set_tensor(self.input["index"], batch)
        self.interpreter.invoke()
        return as_maps(self.interpreter.get_tensor(self.output["index"])[0])


def load_limits(folder: Path) -> dict:
    return json.loads((folder / "phone.json").read_text(encoding="utf-8"))
