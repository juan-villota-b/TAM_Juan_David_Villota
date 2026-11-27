"""Checks for the first-convolution visualizations added to the web app."""

from __future__ import annotations

import numpy as np
import pytest

from mnist_app.model import build_cnn, build_dense
from mnist_app.visuals import (
    conv1_maps,
    conv_submodel,
    filters_grid,
    first_conv_layer,
    maps_grid,
)


def test_first_conv_layer_is_the_3x3_with_32_filters() -> None:
    layer = first_conv_layer(build_cnn())

    assert layer.__class__.__name__ == "Conv2D"
    assert layer.filters == 32
    assert layer.kernel_size == (3, 3)


def test_first_conv_layer_rejects_models_without_convolutions() -> None:
    with pytest.raises(ValueError):
        first_conv_layer(build_dense())


def test_conv1_maps_return_one_map_per_filter() -> None:
    model = build_cnn()
    maps = conv1_maps(conv_submodel(model), np.zeros((28, 28), dtype=np.uint8))

    # 3x3 kernel, no padding: 28 - 3 + 1 = 26
    assert maps.shape == (26, 26, 32)
    assert np.isfinite(maps).all()


def test_maps_grid_has_one_cell_per_map() -> None:
    maps = np.zeros((26, 26, 32), dtype="float32")
    grid = maps_grid(maps, columns=8, cell=48, gap=4)

    assert grid.size == (8 * 48 + 9 * 4, 4 * 48 + 5 * 4)
    assert grid.mode == "L"


def test_maps_grid_survives_flat_maps() -> None:
    """A dead filter must not divide by zero."""
    maps = np.zeros((26, 26, 32), dtype="float32")
    grid = maps_grid(maps)

    assert grid.getextrema() == (0, 0)


def test_filters_grid_resizes_the_tiny_kernels() -> None:
    grid = filters_grid(build_cnn(), columns=8, cell=48, gap=4)

    assert grid.size == (8 * 48 + 9 * 4, 4 * 48 + 5 * 4)
    assert grid.mode == "L"
