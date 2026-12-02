"""Export Keras .keras artifacts to the compact TAMW tensor format.

The service does not ship TensorFlow: the trained weights are extracted once,
stored as raw little-endian float32 tensors with a tiny header, and embedded in
the Go binary. This script is the only step that needs h5py.

Format (little endian):
    magic  4 bytes  "TAMW"
    version u32     = 1
    count   u32
    for each tensor:
        nameLen u32, name bytes
        rank    u32
        dims    rank * u32
        data    product(dims) * f32
"""

from __future__ import annotations

import argparse
import io
import json
import struct
import zipfile
from pathlib import Path

import h5py
import numpy as np


def read_archive(path: Path) -> tuple[dict, h5py.File]:
    with zipfile.ZipFile(path) as archive:
        config = json.loads(archive.read("config.json"))
        weights = archive.read("model.weights.h5")
    return config, h5py.File(io.BytesIO(weights), "r")


def collect(config: dict, weights: h5py.File) -> list[tuple[str, np.ndarray]]:
    """Return the trainable tensors of every Dense/Conv2D layer, in model order."""
    out: list[tuple[str, np.ndarray]] = []
    for layer in config["config"]["layers"]:
        if layer["class_name"] not in {"Dense", "Conv2D"}:
            continue
        name = layer["config"]["name"]
        group = weights[f"layers/{name}/vars"]
        for key, tensor in sorted(group.items(), key=lambda item: int(item[0])):
            suffix = "w" if int(key) == 0 else "b"
            out.append((f"{name}.{suffix}", np.asarray(tensor, dtype="<f4")))
    return out


def write_blob(path: Path, tensors: list[tuple[str, np.ndarray]]) -> None:
    with path.open("wb") as handle:
        handle.write(b"TAMW")
        handle.write(struct.pack("<II", 1, len(tensors)))
        for name, array in tensors:
            encoded = name.encode("utf-8")
            handle.write(struct.pack("<I", len(encoded)))
            handle.write(encoded)
            handle.write(struct.pack("<I", array.ndim))
            for dim in array.shape:
                handle.write(struct.pack("<I", int(dim)))
            handle.write(array.astype("<f4").tobytes(order="C"))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True, help="Directory with .keras files")
    parser.add_argument("--output", type=Path, required=True, help="Output directory")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    manifest = {}
    for model, filename in (("dense", "mnist_mlp"), ("conv", "mnist_cnn")):
        config, weights = read_archive(args.input / f"{filename}.keras")
        tensors = collect(config, weights)
        out = args.output / f"{model}.tamw"
        write_blob(out, tensors)
        total = sum(int(np.prod(t.shape)) for _, t in tensors)
        manifest[model] = {
            "file": out.name,
            "tensors": [{"name": n, "shape": list(t.shape)} for n, t in tensors],
            "params": total,
            "bytes": out.stat().st_size,
        }
        print(f"{model}: {len(tensors)} tensors, {total} params, {out.stat().st_size / 1e6:.2f} MB")

    (args.output / "mnist.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
