"""Finish the clean-target synthetic variants.

W=16 and W=32 were trained by the previous run; this script loads those TAMW
files, evaluates them on the same validation split, trains W=64 if it is
missing, and writes the `variants` section of `series.json`. Evaluation is
batched, so it is much faster than the per-sample `evaluate_set` used during
training.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import tensorflow as tf

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_series import (  # noqa: E402
    KINDS,
    LABELS,
    SYNTHETIC,
    export,
    fit,
    synthetic_set,
    write_blob,
)
from series_reference import build, weights_for  # noqa: E402
from tamw import read as read_tamw  # noqa: E402

tf.config.set_visible_devices([], "GPU")
tf.keras.utils.set_random_seed(0)
sys.stdout.reconfigure(line_buffering=True)

ROOT = Path(__file__).resolve().parent.parent
ASSETS = ROOT / "src" / "assets" / "series"
H = SYNTHETIC["h"]
# The clean-target networks are strongest when the window covers more than one
# cycle; the 64-point variant is the default. W=16 and W=32 remain selectable.
DEFAULT_W = SYNTHETIC.get("default_window", 64)


def evaluate_batch(model, kind: str, X: np.ndarray, Y: np.ndarray):
    mean = X.mean(axis=1, keepdims=True)
    sd = X.std(axis=1, keepdims=True)
    sd = np.where(sd < 1e-8, 1.0, sd)
    Xn = (X - mean) / sd
    inp = Xn if kind == "dnn" else Xn[..., None]
    pred = model.predict(inp, batch_size=128, verbose=0) * sd + mean
    err = np.abs(Y - pred)
    return float(err.mean()), float(np.sqrt((err**2).mean()))


def variant_for(w: int):
    file = "sintetica.tamw" if w == SYNTHETIC["w"] else f"sintetica_w{w}.tamw"
    path = ASSETS / file
    rng = np.random.default_rng(2026 + w)
    Xn, Yn, _, _ = synthetic_set(rng, series=600, per_series=24, w=w, h=H)
    Xv, Yv, _, _ = synthetic_set(rng, series=100, per_series=16, w=w, h=H)

    tensors: list[tuple[str, np.ndarray]] = []
    models = []
    if path.exists():
        blob = read_tamw(path)
        print(f"W={w}: loaded {file}")
        for kind in KINDS:
            model = build(kind, w, H)
            model.set_weights(weights_for(blob, kind))
            mae, rmse = evaluate_batch(model, kind, Xv, Yv)
            models.append({
                "id": kind, "name": LABELS[kind], "params": int(model.count_params()),
                "test_mae": mae, "test_rmse": rmse, "epochs": 0,
            })
            print(f"  {kind}: MAE {mae:.4f} RMSE {rmse:.4f}")
    else:
        print(f"W={w}: training {file}")
        for kind in KINDS:
            model, epochs = fit(kind, w, H, Xn, Yn, epochs=120, batch=128)
            mae, rmse = evaluate_batch(model, kind, Xv, Yv)
            params = export(model, kind, tensors)
            models.append({
                "id": kind, "name": LABELS[kind], "params": params,
                "test_mae": mae, "test_rmse": rmse, "epochs": epochs,
            })
            print(f"  {kind}: MAE {mae:.4f} RMSE {rmse:.4f} epochs {epochs}")
        write_blob(path, tensors)

    return {"window": w, "file": file, "models": models}


def main() -> int:
    variants = [variant_for(w) for w in SYNTHETIC["windows"]]
    default = next(v for v in variants if v["window"] == DEFAULT_W)
    entry = {
        "id": SYNTHETIC["id"],
        "name": SYNTHETIC["name"],
        "unit": SYNTHETIC["unit"],
        "place": SYNTHETIC["place"],
        "source": SYNTHETIC["source"],
        "csv": "",
        "period": 0,
        "window": DEFAULT_W,
        "horizon": H,
        "anchor": SYNTHETIC["anchor"],
        "windows": SYNTHETIC["windows"],
        "split": SYNTHETIC["split"],
        "points": SYNTHETIC["points"],
        "synthetic": True,
        "defaults": SYNTHETIC["defaults"],
        "ranges": SYNTHETIC["ranges"],
        "models": default["models"],
        "variants": variants,
    }

    path = ASSETS / "series.json"
    metas = json.loads(path.read_text()) if path.exists() else []
    metas = [m for m in metas if m.get("id") != "sintetica"]
    metas.append(entry)
    path.write_text(json.dumps(metas, indent=2) + "\n")
    print(f"wrote {path} with {len(variants)} variants")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
