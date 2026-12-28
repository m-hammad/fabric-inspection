"""The small network. It has the same plan as the finder, but everything is thinner.

It starts from the smallest MobileNetV2 that comes with Keras (alpha 0.35: about a third of the
channels), pretrained on ordinary photos. Every layer is one that can be turned into whole numbers
(int8) afterwards: batch normalisation, ReLU6, and doubling the size by repeating values.
"""

from __future__ import annotations

import keras
from keras import layers

STRIDE = 4  # one answer for every 4 x 4 pixels, like the finder
# The last layers before each halving of the size, at 1/4, 1/8 and 1/16 of the photo.
TAPS = ("block_3_expand_relu", "block_6_expand_relu", "block_13_expand_relu")


def phone_model(kinds: int, side: int, *, pretrained: bool = True) -> keras.Model:
    """side x side x RGB (0 to 255) in; out: at a quarter of the size, the certainty that there is
    a fault, followed by one share per kind (they add up to 1)."""
    photo = keras.Input((side, side, 3), name="photo")
    backbone = keras.applications.MobileNetV2(
        input_shape=(side, side, 3),
        alpha=0.35,
        include_top=False,
        weights="imagenet" if pretrained else None,
    )
    taps = keras.Model(backbone.input, [backbone.get_layer(name).output for name in TAPS])
    for layer in taps.layers:
        # The averages from the ordinary photos stay as they are: small batches are too noisy.
        if isinstance(layer, layers.BatchNormalization):
            layer.trainable = False

    f4, f8, f16 = taps(layers.Rescaling(1 / 127.5, offset=-1)(photo))
    x = mix(narrow(f16, 48), 48)
    x = mix(layers.Add()([narrow(f8, 48), layers.UpSampling2D(2)(x)]), 48)
    x = mix(layers.Add()([narrow(f4, 48), layers.UpSampling2D(2)(x)]), 48)
    where = layers.Conv2D(
        1, 1, activation="sigmoid", bias_initializer=keras.initializers.Constant(-3.9)
    )(x)
    what = layers.Softmax()(layers.Conv2D(kinds, 1)(x))
    return keras.Model(photo, layers.Concatenate(name="answer")([where, what]), name="phone")


def narrow(x, channels: int):
    return layers.BatchNormalization()(layers.Conv2D(channels, 1, use_bias=False)(x))


def mix(x, channels: int):
    """Looks at the neighbourhood per channel, then mixes the channels; twice."""
    for _ in range(2):
        x = layers.DepthwiseConv2D(3, padding="same", use_bias=False)(x)
        x = layers.BatchNormalization()(x)
        x = layers.Conv2D(channels, 1, use_bias=False)(x)
        x = layers.ReLU(6.0)(layers.BatchNormalization()(x))
    return x
