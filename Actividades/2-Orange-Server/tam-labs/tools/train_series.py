"""Train the window models for the time-series lab.

Three datasets:
  temperatura  real, daily minimum temperature (Melbourne, 1981-1990)
  pasajeros    real, monthly airline passengers (1949-1960)
  sintetica    generated cosine with adjustable amplitude, period, phase, offset and noise

Four neural architectures per dataset:
  dnn    two dense layers
  rnn    SimpleRNN
  lstm   LSTM
  gru    GRU

All of them receive a window W, normalised with that window's own mean and std.
The real-series models predict (y[t+h] - y[t]) / window_std and anchor at the
last observed value. The synthetic models are trained against the clean cosine:
the input is the noisy observation and the target is (clean[t+h] - window_mean)
/ window_std, so the network learns the signal instead of the noise. Synthetic
variants are trained for W=16, 32 and 64 with the same horizon.
"""

from __future__ import annotations

import argparse
import csv
import json
import struct
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers

tf.config.set_visible_devices([], "GPU")
tf.keras.utils.set_random_seed(0)

ROOT = Path(__file__).resolve().parent.parent

REAL = {
    "pasajeros": {
        "file": "airline-passengers.csv",
        "column": 1,
        "name": "Pasajeros aéreos mensuales",
        "unit": "miles de pasajeros",
        "place": "1949–1960",
        "source": "Box & Jenkins (1976), vía jbrownlee/Datasets)",
        "period": 12,
        "w": 24,
        "h": 12,
        "windows": [16, 24, 32],
    },
}

SYNTHETIC = {
    "id": "sintetica",
    "name": "Serie sintética",
    "unit": "",
    "place": "coseno con ruido",
    "source": "generador incluido en el servidor",
    "period": 0,
    "w": 32,
    "default_window": 64,
    "h": 16,
    "windows": [16, 32, 64],
    "anchor": "mean",
    "points": 720,
    "split": 240,
    "defaults": {"amp": 2.0, "period": 48.0, "phase": 0.0, "noise": 0.15, "offset": 2.5, "seed": 42},
    "ranges": {
        "amp": [0.5, 3.0],
        "period": [24.0, 120.0],
        "phase": [0.0, 6.283185307179586],
        "noise": [0.0, 0.8],
        "offset": [0.0, 5.0],
    },
}

KINDS = ("dnn", "rnn", "lstm", "gru")
LABELS = {"dnn": "DNN", "rnn": "RNN", "lstm": "LSTM", "gru": "GRU"}


def real_path(name: str) -> Path:
    cfg = REAL[name]
    for base in (ROOT / "data", ROOT / "src" / "assets" / "series"):
        path = base / cfg["file"]
        if path.exists():
            return path
    return ROOT / "data" / cfg["file"]


def load_real(name: str) -> tuple[np.ndarray, list[str]]:
    cfg = REAL[name]
    with real_path(name).open() as handle:
        rows = list(csv.reader(handle))[1:]
    values = np.array([float(r[cfg["column"]]) for r in rows], dtype="float64")
    labels = [r[0] for r in rows]
    return values, labels


def window_matrix(y: np.ndarray, w: int, h: int):
    n = len(y) - w - h + 1
    X = np.stack([y[i : i + w] for i in range(n)])
    Y = np.stack([y[i + w : i + w + h] for i in range(n)])
    anchor = y[w - 1 : w - 1 + n][:, None]
    mean = X.mean(axis=1, keepdims=True)
    sd = X.std(axis=1, keepdims=True)
    sd = np.where(sd < 1e-8, 1.0, sd)
    return (X - mean) / sd, (Y - anchor) / sd, X, Y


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
    model = tf.keras.Model(inp, out)
    model.compile(optimizer=tf.keras.optimizers.Adam(2e-3), loss="mse", metrics=["mae"])
    return model


def fit(kind: str, w: int, h: int, Xn: np.ndarray, Yn: np.ndarray, epochs: int, batch: int):
    X = Xn if kind == "dnn" else Xn[..., None]
    model = build(kind, w, h)
    history = model.fit(
        X,
        Yn,
        epochs=epochs,
        batch_size=batch,
        verbose=0,
        validation_split=0.12,
        callbacks=[tf.keras.callbacks.EarlyStopping(patience=20, restore_best_weights=True)],
    )
    return model, len(history.history["loss"])


def predict(model, kind: str, window: np.ndarray, anchor: str = "last") -> np.ndarray:
    mean, sd = window.mean(), window.std()
    if sd < 1e-8:
        sd = 1.0
    x = ((window - mean) / sd).astype("float32")
    x = x[None, :] if kind == "dnn" else x[None, :, None]
    delta = model.predict(x, verbose=0)[0] * sd
    center = mean if anchor == "mean" else window[-1]
    return center + delta


def evaluate_real(model, kind: str, y: np.ndarray, split: int, w: int, h: int):
    abs_err, sq_err = [], []
    for t in range(split, len(y) - h):
        pred = predict(model, kind, y[t - w + 1 : t + 1])
        err = np.abs(y[t + 1 : t + 1 + h] - pred)
        abs_err.append(float(err.mean()))
        sq_err.append(float((err**2).mean()))
    return float(np.mean(abs_err)), float(np.sqrt(np.mean(sq_err)))


def synthetic(rng, n: int, amp: float, period: float, phase: float, offset: float, noise: float) -> np.ndarray:
    t = np.arange(n)
    clean = offset + amp * np.cos(2 * np.pi * t / period + phase)
    return clean + rng.normal(0.0, noise, n)


def synthetic_set(rng, series: int, per_series: int, w: int, h: int):
    windows, futures = [], []
    for _ in range(series):
        amp = rng.uniform(*SYNTHETIC["ranges"]["amp"])
        period = rng.uniform(*SYNTHETIC["ranges"]["period"])
        phase = rng.uniform(*SYNTHETIC["ranges"]["phase"])
        offset = rng.uniform(*SYNTHETIC["ranges"]["offset"])
        noise = rng.uniform(*SYNTHETIC["ranges"]["noise"])
        length = w + h + 60
        t = np.arange(length)
        clean = offset + amp * np.cos(2 * np.pi * t / period + phase)
        noisy = clean + rng.normal(0.0, noise, length)
        origins = rng.integers(0, length - w - h + 1, size=per_series)
        for origin in origins:
            windows.append(noisy[origin : origin + w])
            futures.append(clean[origin + w : origin + w + h])
    X = np.stack(windows)
    Y = np.stack(futures)
    mean = X.mean(axis=1, keepdims=True)
    sd = X.std(axis=1, keepdims=True)
    sd = np.where(sd < 1e-8, 1.0, sd)
    return (X - mean) / sd, (Y - mean) / sd, X, Y


def evaluate_set(model, kind: str, X: np.ndarray, Y: np.ndarray):
    abs_err, sq_err = [], []
    for i in range(len(X)):
        pred = predict(model, kind, X[i], anchor="mean")
        err = np.abs(Y[i] - pred)
        abs_err.append(float(err.mean()))
        sq_err.append(float((err**2).mean()))
    return float(np.mean(abs_err)), float(np.sqrt(np.mean(sq_err)))


def write_blob(path: Path, tensors: list[tuple[str, np.ndarray]]) -> None:
    with path.open("wb") as handle:
        handle.write(b"TAMW")
        handle.write(struct.pack("<II", 1, len(tensors)))
        for name, array in tensors:
            encoded = name.encode()
            handle.write(struct.pack("<I", len(encoded)))
            handle.write(encoded)
            handle.write(struct.pack("<I", array.ndim))
            for dim in array.shape:
                handle.write(struct.pack("<I", int(dim)))
            handle.write(np.asarray(array, dtype="<f4").tobytes(order="C"))


def export(model, kind: str, out: list[tuple[str, np.ndarray]]) -> int:
    if kind == "dnn":
        layers_to_export = [model.get_layer(n) for n in ("dense", "dense_1", "out")]
        for layer in layers_to_export:
            w, b = layer.get_weights()
            out.append((f"{kind}.{layer.name}.w", w))
            out.append((f"{kind}.{layer.name}.b", b))
    else:
        rec = model.get_layer("rec")
        for name, array in zip(("kernel", "recurrent", "bias"), rec.get_weights()):
            out.append((f"{kind}.rec.{name}", array))
        w, b = model.get_layer("out").get_weights()
        out.append((f"{kind}.out.w", w))
        out.append((f"{kind}.out.b", b))
    return int(model.count_params())


def train_real(name: str, out_dir: Path) -> dict:
    cfg = REAL[name]
    y, labels = load_real(name)
    h = cfg["h"]
    default_window = cfg["w"]
    windows = cfg.get("windows", [default_window])
    split = int(len(y) * 0.7)
    (out_dir / cfg["file"]).write_bytes(real_path(name).read_bytes())

    default_models = None
    variants = []
    for w in windows:
        Xn, Yn, _, _ = window_matrix(y[:split], w, h)
        tensors: list[tuple[str, np.ndarray]] = []
        models = []
        for kind in KINDS:
            model, epochs = fit(kind, w, h, Xn, Yn, epochs=350, batch=32)
            mae, rmse = evaluate_real(model, kind, y, split, w, h)
            params = export(model, kind, tensors)
            models.append({"id": kind, "name": LABELS[kind], "params": params,
                           "test_mae": mae, "test_rmse": rmse, "epochs": epochs})
            print(f"  {name}/w{w}/{kind}: {params} params, {epochs} epochs, MAE {mae:.3f}")

        file = f"{name}.tamw" if w == default_window else f"{name}_w{w}.tamw"
        write_blob(out_dir / file, tensors)
        variants.append({"window": w, "file": file, "models": models})
        if w == default_window:
            default_models = models

    if default_models is None:
        default_models = variants[0]["models"]

    return {
        "id": name,
        "name": cfg["name"],
        "unit": cfg["unit"],
        "place": cfg["place"],
        "source": cfg["source"],
        "csv": cfg["file"],
        "period": cfg["period"],
        "window": default_window,
        "windows": windows,
        "horizon": h,
        "split": split,
        "points": int(len(y)),
        "synthetic": False,
        "date_start": labels[0],
        "date_end": labels[-1],
        "models": default_models,
        "variants": variants,
    }


def train_synthetic(out_dir: Path) -> dict:
    h = SYNTHETIC["h"]
    windows = SYNTHETIC["windows"]
    default_window = SYNTHETIC.get("default_window", SYNTHETIC["w"])
    default_models = None
    variants = []

    for w in windows:
        rng = np.random.default_rng(2026 + w)
        Xn, Yn, _, _ = synthetic_set(rng, series=600, per_series=24, w=w, h=h)
        Xv, Yv, _, _ = synthetic_set(rng, series=100, per_series=16, w=w, h=h)

        tensors: list[tuple[str, np.ndarray]] = []
        models = []
        for kind in KINDS:
            model, epochs = fit(kind, w, h, Xn, Yn, epochs=120, batch=128)
            mae, rmse = evaluate_set(model, kind, Xv, Yv)
            params = export(model, kind, tensors)
            models.append({"id": kind, "name": LABELS[kind], "params": params,
                           "test_mae": mae, "test_rmse": rmse, "epochs": epochs})
            print(f"  sintetica/w{w}/{kind}: {params} params, {epochs} epochs, MAE {mae:.3f}")

        file = "sintetica.tamw" if w == SYNTHETIC["w"] else f"sintetica_w{w}.tamw"
        write_blob(out_dir / file, tensors)
        variants.append({"window": w, "file": file, "models": models})
        if w == default_window:
            default_models = models

    if default_models is None:
        default_models = variants[0]["models"]

    return {
        "id": SYNTHETIC["id"],
        "name": SYNTHETIC["name"],
        "unit": SYNTHETIC["unit"],
        "place": SYNTHETIC["place"],
        "source": SYNTHETIC["source"],
        "csv": "",
        "period": 0,
        "window": default_window,
        "horizon": h,
        "anchor": SYNTHETIC["anchor"],
        "windows": windows,
        "split": SYNTHETIC["split"],
        "points": SYNTHETIC["points"],
        "synthetic": True,
        "defaults": SYNTHETIC["defaults"],
        "ranges": SYNTHETIC["ranges"],
        "models": default_models,
        "variants": variants,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--synthetic-only", action="store_true",
                        help="retrain only the synthetic clean-target variants")
    parser.add_argument("--real-only", action="store_true",
                        help="retrain only the real series variants and drop retired series")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    if args.synthetic_only:
        entry = train_synthetic(args.output)
        path = args.output / "series.json"
        metas = []
        if path.exists():
            metas = json.loads(path.read_text())
            metas = [m for m in metas if m.get("id") != "sintetica"]
        metas.append(entry)
        path.write_text(json.dumps(metas, indent=2) + "\n")
        return 0

    if args.real_only:
        entries = [train_real(name, args.output) for name in REAL]
        path = args.output / "series.json"
        metas = []
        if path.exists():
            metas = json.loads(path.read_text())
        retired = {"temperatura"}
        ids = {entry["id"] for entry in entries}
        metas = [m for m in metas if m.get("id") not in ids and m.get("id") not in retired]
        metas.extend(entries)
        order = {"pasajeros": 0, "sintetica": 1}
        metas.sort(key=lambda m: order.get(m.get("id"), 9))
        path.write_text(json.dumps(metas, indent=2) + "\n")
        return 0

    metas = [train_real(name, args.output) for name in REAL]
    metas.append(train_synthetic(args.output))
    (args.output / "series.json").write_text(json.dumps(metas, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
