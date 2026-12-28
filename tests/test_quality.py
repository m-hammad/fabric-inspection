from __future__ import annotations

import io

import cv2
import numpy as np
import pytest
from PIL import Image

from fabric.config import Settings
from fabric.pixels import NotAPhoto, pad, read_photo, resize
from fabric.quality import problem_with
from tests.cloth import plain

SETTINGS = Settings(_env_file=None)


def test_a_normal_photo_is_fine():
    assert problem_with(plain(), SETTINGS) is None


@pytest.mark.parametrize(
    ("photo", "reason"),
    [
        (plain() // 8, "too dark"),
        (np.full((240, 320, 3), 252, np.uint8), "too bright"),
        (cv2.GaussianBlur(plain(), (0, 0), 6), "blurred"),
        (plain(100, 320), "too small"),
    ],
)
def test_a_bad_photo_says_what_to_do(photo: np.ndarray, reason: str):
    assert reason in problem_with(photo, SETTINGS)


def test_a_photo_is_never_enlarged():
    assert resize(plain(), 1000).shape == (240, 320, 3)
    assert resize(plain(), 160).shape == (120, 160, 3)


def test_the_added_edge_can_be_cut_off_again():
    photo = plain(230, 310)
    wide = pad(photo, 32)
    assert wide.shape == (256, 320, 3) and np.array_equal(wide[:230, :310], photo)


def test_something_else_than_a_photo_is_refused():
    with pytest.raises(NotAPhoto):
        read_photo(b"%PDF-1.7 not a photo")


@pytest.mark.parametrize("kind", ["JPEG", "PNG", "WEBP"])
def test_damaged_files_always_get_the_same_answer(kind: str):
    """Pillow has many errors for broken files; the app knows only one."""
    file = io.BytesIO()
    rng = np.random.default_rng(0)
    Image.fromarray(rng.integers(0, 255, (64, 80, 3), np.uint8)).save(file, kind)
    whole, refused = file.getvalue(), 0
    for _ in range(300):
        broken = bytearray(whole[: rng.integers(1, len(whole))])
        broken[rng.integers(min(60, len(broken)))] = rng.integers(256)
        try:
            read_photo(bytes(broken))
        except NotAPhoto:
            refused += 1
    assert refused > 200


def test_unusual_formats_are_refused():
    file = io.BytesIO()
    Image.new("RGB", (64, 80)).save(file, "TIFF")
    with pytest.raises(NotAPhoto):
        read_photo(file.getvalue())
