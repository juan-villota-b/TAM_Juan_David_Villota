"""Compare candidate window models for the time-series lab.

Variants for the MLP:
  A  raw values, z-scored with training statistics
  C  per-window normalisation, target = (y[t+h] - y[t]) / window_std

Baselines: naive, seasonal naive, and an online ridge AR refit at every origin.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import tensorflow as tf

tf.config.set_visible_devices([], "GPU")
tf.keras.utils.set_random_seed(0)

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"


def load(name: str) -> np.ndarray:
    import csv

    if name == "temperatura":
        with (DATA / "daily-min-temperatures.csv").open() as handle:
            rows = list(csv.reader(handle))[1:]
        return np.array([float(r[1]) for r in rows], dtype="float64")
    with (DATA / "airline-passengers.csv").open() as handle:
        rows = list(csv.reader(handle))[1:]
    return np.array([float(r[1]) for r in rows], dtype="float64")


def windows(y: np.ndarray, w: int, h: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = len(y) - w - h + 1
    X = np.stack([y[i : i + w] for i in range(n)])
    Y = np.stack([y[i + w : i + w + h] for i in range(n)])
    return X, Y, np.arange(n)


def per_window(X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mean = X.mean(axis=1, keepdims=True)
    std = X.std(axis=1, keepdims=True)
    std = np.where(std < 1e-8, 1.0, std)
    return (X - mean) / std, mean, std


def ridge_forecast(history: np.ndarray, w: int, h: int, lam: float = 1.0) -> np.ndarray:
    """Direct multi-step ridge on the last w lags, refit with pre-origin data."""
    n = len(history) - w - h + 1
    X = np.stack([history[i : i + w] for i in range(n)])
    Y = np.stack([history[i + w : i + w + h] for i in range(n)])
    xm, ym = X.mean(axis=0), Y.mean(axis=0)
    Xc, Yc = X - xm, Y - ym
    A = Xc.T @ Xc + lam * np.eye(w)
    B = np.linalg.solve(A, Xc.T @ Yc)
    return (history[-w:] - xm) @ B + ym


def build_mlp(w: int, h: int) -> tf.keras.Model:
    inp = tf.keras.layers.Input((w,))
    x = tf.keras.layers.Dense(64, activation="relu")(inp)
    x = tf.keras.layers.Dense(64, activation="relu")(x)
    out = tf.keras.layers.Dense(h)(x)
    model = tf.keras.Model(inp, out)
    model.compile(optimizer=tf.keras.optimizers.Adam(2e-3), loss="mse", metrics=["mae"])
    return model


def evaluate(name: str, w: int, h: int, period: int) -> dict:
    y = load(name)
    split = int(len(y) * 0.7)
    train = y[:split]
    test_origins = range(split, len(y) - h, 5)

    results: dict[str, list[float]] = {}

    # baselines
    naive, seasonal = [], []
    for t in test_origins:
        naive.append(np.mean(np.abs(y[t + 1 : t + 1 + h] - y[t])))
        s = y[t + 1 - period : t + 1 - period + h]
        seasonal.append(np.mean(np.abs(y[t + 1 : t + 1 + h] - s)))
    results["naive"] = [float(np.mean(naive))]
    results["seasonal"] = [float(np.mean(seasonal))]

    # ridge, refit per origin on all data before t
    ridge = []
    for t in test_origins:
        pred = ridge_forecast(y[: t + 1], w, h)
        ridge.append(np.mean(np.abs(y[t + 1 : t + 1 + h] - pred)))
    results["ridge"] = [float(np.mean(ridge))]

    # MLP A: global train z-score, level target
    mua, sda = train.mean(), train.std()
    Xa, Ya, _ = windows(train, w, h)
    Xa = (Xa - mua) / sda
    Ya = (Ya - mua) / sda
    model_a = build_mlp(w, h)
    model_a.fit(Xa, Ya, epochs=300, batch_size=32, verbose=0,
                validation_split=0.15, callbacks=[tf.keras.callbacks.EarlyStopping(patience=25, restore_best_weights=True)])
    errs_a = []
    for t in test_origins:
        x = (y[t - w + 1 : t + 1] - mua) / sda
        pred = model_a.predict(x[None], verbose=0)[0] * sda + mua
        errs_a.append(np.mean(np.abs(y[t + 1 : t + 1 + h] - pred)))
    results["mlp_A"] = [float(np.mean(errs_a))]

    # MLP C: per-window normalisation, delta target
    Xc, _, _ = windows(train, w, h)
    Xn, _, _ = per_window(Xc)
    Yd = np.stack([y[i + w : i + w + h] - y[i + w - 1] for i in range(len(train) - w - h + 1)])
    scale = Xc.std(axis=1, keepdims=True)
    scale = np.where(scale < 1e-8, 1.0, scale)
    Yn = Yd / scale
    model_c = build_mlp(w, h)
    model_c.fit(Xn, Yn, epochs=300, batch_size=32, verbose=0,
                validation_split=0.15, callbacks=[tf.keras.callbacks.EarlyStopping(patience=25, restore_best_weights=True)])
    errs_c = []
    for t in test_origins:
        win = y[t - w + 1 : t + 1]
        mean, std = win.mean(), max(win.std(), 1e-8)
        pred = y[t] + model_c.predict(((win - mean) / std)[None], verbose=0)[0] * std
        errs_c.append(np.mean(np.abs(y[t + 1 : t + 1 + h] - pred)))
    results["mlp_C"] = [float(np.mean(errs_c))]

    return {"dataset": name, "w": w, "h": h, "split": split, "mae": {k: v[0] for k, v in results.items()}}


if __name__ == "__main__":
    out = [
        evaluate("temperatura", 30, 14, 365),
        evaluate("pasajeros", 24, 12, 12),
    ]
    print(json.dumps(out, indent=2))
