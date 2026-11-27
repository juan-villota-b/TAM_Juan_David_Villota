"""First-convolution visualizations: learned kernels and activation maps.

Mirrors section 4 of ``MLP_mnist.ipynb``: the trained network is cut at its
first convolution, and its 32 kernels and 32 activation maps are tiled into a
single grayscale PNG that the browser can display.
"""

from __future__ import annotations

from math import ceil

import numpy as np
import tensorflow as tf
from PIL import Image

from mnist_app.predict import model_input

GRID_COLUMNS = 8
CELL_PIXELS = 48
GAP_PIXELS = 4


def first_conv_layer(model) -> tf.keras.layers.Layer:
    """First Conv2D layer in model order."""
    for layer in model.layers:
        if isinstance(layer, tf.keras.layers.Conv2D):
            return layer
    raise ValueError("The model has no Conv2D layer.")


def conv_submodel(model) -> tf.keras.Model:
    """Same input as ``model``, output of its first convolution."""
    return tf.keras.Model(inputs=model.input, outputs=first_conv_layer(model).output)


def conv1_maps(submodel, image_28x28: np.ndarray) -> np.ndarray:
    """Activation maps of the first convolution for one uint8 (28, 28) image."""
    return submodel.predict(model_input(submodel, image_28x28), verbose=0)[0]


def maps_grid(
    maps: np.ndarray,
    columns: int = GRID_COLUMNS,
    cell: int = CELL_PIXELS,
    gap: int = GAP_PIXELS,
) -> Image.Image:
    """Tile one activation map per cell, each stretched to full contrast."""
    return _tile(
        [maps[:, :, index] for index in range(maps.shape[-1])],
        columns=columns,
        cell=cell,
        gap=gap,
        resample=Image.BILINEAR,
    )


def filters_grid(
    model,
    columns: int = GRID_COLUMNS,
    cell: int = CELL_PIXELS,
    gap: int = GAP_PIXELS,
) -> Image.Image:
    """Tile the kernels of the first convolution; the input is grayscale."""
    kernels = first_conv_layer(model).get_weights()[0]
    return _tile(
        [kernels[:, :, 0, index] for index in range(kernels.shape[-1])],
        columns=columns,
        cell=cell,
        gap=gap,
        resample=Image.NEAREST,
    )


def _tile(
    tiles: list[np.ndarray],
    columns: int,
    cell: int,
    gap: int,
    resample: int = Image.BILINEAR,
) -> Image.Image:
    rows = ceil(len(tiles) / columns)
    width = columns * cell + (columns + 1) * gap
    height = rows * cell + (rows + 1) * gap
    grid = Image.new("L", (width, height), 0)
    for index, tile in enumerate(tiles):
        thumbnail = Image.fromarray(_stretch(tile)).resize((cell, cell), resample)
        row, column = divmod(index, columns)
        grid.paste(thumbnail, (gap + column * (cell + gap), gap + row * (cell + gap)))
    return grid


def _stretch(tile: np.ndarray) -> np.ndarray:
    """Scale a tile to the 0-255 range; an all-zero tile stays black."""
    values = np.nan_to_num(tile.astype("float32"))
    low = float(values.min())
    high = float(values.max())
    if high <= low:
        return np.zeros(values.shape, dtype=np.uint8)
    return ((values - low) / (high - low) * 255).astype(np.uint8)
