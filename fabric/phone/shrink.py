"""Shrinks the trained phone model to whole numbers (int8) for LiteRT.

Trained networks calculate with 32-bit numbers. With int8 every number is one of only 256 values,
so the file gets smaller, and many phones calculate faster with it. The price is a small loss of
precision. reports/phase4/ has the sizes, the times and the loss.

To pick good steps between the 256 values, the converter watches the network look at 100 training
photos.
"""

from __future__ import annotations

import os
from collections.abc import Iterable, Iterator
from pathlib import Path

import keras
import numpy as np

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import tensorflow as tf  # noqa: E402

from fabric.phone.look import squashed  # noqa: E402


def for_one_photo(model: keras.Model) -> keras.Model:
    """The same model for exactly one photo at a time. A trained model takes any number of them,
    and the program that runs it in the browser refuses that. The one for Python doesn't."""
    photo = keras.Input(batch_shape=(1, *model.input_shape[1:]), name="photo")
    return keras.Model(photo, model(photo), name=model.name)


def shrink(model: keras.Model, photos: Iterable[np.ndarray], file: Path) -> Path:
    """Photo in and answer out stay ordinary numbers; everything in between is int8."""
    side = model.input_shape[1]

    def examples() -> Iterator[list[np.ndarray]]:
        for photo in photos:
            yield [squashed(photo, side)[None].astype(np.float32)]

    converter = tf.lite.TFLiteConverter.from_keras_model(for_one_photo(model))
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = examples
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    return write(converter, file)


def unshrunk(model: keras.Model, file: Path) -> Path:
    """The same network with its 32-bit numbers, for the comparison."""
    return write(tf.lite.TFLiteConverter.from_keras_model(for_one_photo(model)), file)


def write(converter: tf.lite.TFLiteConverter, file: Path) -> Path:
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_bytes(converter.convert())
    return file
