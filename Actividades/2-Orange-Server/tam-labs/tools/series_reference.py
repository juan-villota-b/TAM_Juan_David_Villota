"""Generate Keras reference predictions for the series models.

The trained weights live in TAMW; this script rebuilds each architecture, loads
those exact weights and records its prediction for one window per dataset. The
Go validator runs the same window and compares.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tamw import read as read_tamw  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
ASSETS = ROOT / "src" / "assets" / "series"
OUT = ROOT / "ref" / "series_ref.json"

tf.config.set_visible_devices([], "GPU")
tf.keras.utils.set_random_seed(0)


def build(kind: str, w: int, h: int) -> tf.keras.Model:
    if kind == "dnn":
        inp = tf.keras.layers.Input((w,), name="window")
        x = layers.Dense(64, activation="relu", name="dense")(inp)
        x = layers.Dense(64, activation="relu", name="dense_1")(x)
    else:
        inp = tf.keras.layers.Input((w, 1), name="window")
        if kind == "rnn":
            x = layers.SimpleRNN(32, name="rec")(inp)
        elif kind == "lstm":
            x = layers.LSTM(32, name="rec")(inp)
        elif kind == "gru":
            x = layers.GRU(32, name="rec")(inp)
        else:
            raise ValueError(kind)
    out = layers.Dense(h, name="out")(x)
    return tf.keras.Model(inp, out)


def weights_for(blob: dict[str, np.ndarray], kind: str) -> list[np.ndarray]:
    if kind == "dnn":
        return [
            blob["dnn.dense.w"], blob["dnn.dense.b"],
            blob["dnn.dense_1.w"], blob["dnn.dense_1.b"],
            blob["dnn.out.w"], blob["dnn.out.b"],
        ]
    return [
        blob[f"{kind}.rec.kernel"], blob[f"{kind}.rec.recurrent"], blob[f"{kind}.rec.bias"],
        blob[f"{kind}.out.w"], blob[f"{kind}.out.b"],
    ]


def predict(model, kind: str, window: np.ndarray, anchor: str = "last") -> np.ndarray:
    mean, sd = window.mean(), window.std()
    if sd < 1e-8:
        sd = 1.0
    x = ((window - mean) / sd).astype("float32")
    x = x[None, :] if kind == "dnn" else x[None, :, None]
    delta = model.predict(x, verbose=0)[0] * sd
    center = mean if anchor == "mean" else window[-1]
    return center + delta


def real_window(ds: dict) -> np.ndarray:
    with (ASSETS / ds["csv"]).open() as handle:
        rows = list(csv.reader(handle))[1:]
    y = np.array([float(r[1]) for r in rows])
    origin = ds["split"] + (120 if ds["id"] == "temperatura" else 10)
    return y[origin - ds["window"] + 1 : origin + 1]


def synthetic_window(ds: dict) -> np.ndarray:
    p = ds["defaults"]
    rng = np.random.default_rng(p["seed"])
    t = np.arange(ds["points"])
    y = p["offset"] + p["amp"] * np.cos(2 * np.pi * t / p["period"] + p["phase"])
    y = y + rng.normal(0.0, p["noise"], len(t))
    origin = 400
    return y[origin - ds["window"] + 1 : origin + 1]


def main() -> int:
    metas = json.loads((ASSETS / "series.json").read_text())
    cases = []
    for ds in metas:
        weights = f"{ds['id']}.tamw"
        for variant in ds.get("variants", []):
            if variant["window"] == ds["window"]:
                weights = variant["file"]
                break
        blob = read_tamw(ASSETS / weights)
        window = synthetic_window(ds) if ds["synthetic"] else real_window(ds)
        for info in ds["models"]:
            kind = info["id"]
            model = build(kind, ds["window"], ds["horizon"])
            model.set_weights(weights_for(blob, kind))
            pred = predict(model, kind, window, anchor=ds.get("anchor", "last"))
            cases.append({
                "dataset": ds["id"],
                "kind": kind,
                "window": [float(v) for v in window],
                "pred": [float(v) for v in pred],
            })
            print(f"{ds['id']}/{kind}: pred[:3] {np.round(pred[:3], 4)}")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(cases) + "\n")
    print(f"wrote {OUT} ({len(cases)} cases)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
