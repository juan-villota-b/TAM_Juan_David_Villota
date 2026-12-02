"""Generate reference outputs from the original Keras models.

Produces:
  ref/mnist_ref.json     accuracy on the full test set + probabilities for 200 cases
  ref/preproc/cases/*.png  input images for the preprocessing parity test
  ref/preproc/expected.bin 784 bytes per case, in the order of cases.json
  ref/preproc/cases.json   case metadata
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import tensorflow as tf
from PIL import Image, ImageFilter

ROOT = Path(__file__).resolve().parent.parent
PROJECT = Path(__file__).resolve().parents[3] / "1-Mnist"
sys.path.insert(0, str(PROJECT / "src"))

from mnist_app.preprocess import preprocess_image  # noqa: E402

MNIST = PROJECT / "build/kaggle/payload/data/mnist.npz"

tf.config.set_visible_devices([], "GPU")
tf.keras.utils.set_random_seed(0)


def load_images():
    data = np.load(MNIST)
    return data["x_test"], data["y_test"]


def predict(model, images: np.ndarray) -> np.ndarray:
    flat = images.reshape(len(images), -1).astype("float32") / 255.0
    batched = images[..., None].astype("float32") / 255.0
    shape = model.input_shape
    rank = len(shape[0] if isinstance(shape, list) else shape)
    batch = batched if rank == 4 else flat
    return model.predict(batch, batch_size=512, verbose=0)


def main() -> int:
    out = ROOT / "ref"
    (out / "preproc" / "cases").mkdir(parents=True, exist_ok=True)

    x_test, y_test = load_images()
    models = {
        "dense": tf.keras.models.load_model(ROOT / "data" / "mnist_mlp.keras"),
        "conv": tf.keras.models.load_model(ROOT / "data" / "mnist_cnn.keras"),
    }

    payload = {"accuracy": {}, "cases": []}
    probs = {}
    for key, model in models.items():
        p = predict(model, x_test)
        acc = float((p.argmax(axis=1) == y_test).mean())
        payload["accuracy"][key] = acc
        probs[key] = p
        print(f"{key}: test accuracy {acc:.4%}")

    indices = np.arange(0, 10000, 50)[:200]
    for index in indices:
        payload["cases"].append(
            {
                "index": int(index),
                "label": int(y_test[index]),
                "dense": [float(v) for v in probs["dense"][index]],
                "conv": [float(v) for v in probs["conv"][index]],
            }
        )
    (out / "mnist_ref.json").write_text(json.dumps(payload) + "\n")

    # Preprocessing parity cases: raw MNIST digits and photo-like variants.
    cases = []
    expected = bytearray()
    rng = np.random.default_rng(7)
    picks = rng.choice(10000, size=24, replace=False)
    for n, index in enumerate(picks):
        digit = x_test[index]
        variants = []

        # 1. raw MNIST (white ink, black background)
        variants.append(("raw", Image.fromarray(digit, mode="L")))

        # 2. photo-like: black ink on light paper, 4x, blurred and noisy
        big = Image.fromarray(255 - digit, mode="L").resize((112, 112), Image.BICUBIC)
        big = big.filter(ImageFilter.GaussianBlur(1.2))
        canvas = Image.new("L", (160, 160), 236)
        canvas.paste(big, (24, 24))
        noise = rng.normal(0, 6, (160, 160))
        arr = np.clip(np.asarray(canvas, dtype="float32") + noise, 0, 255).astype("uint8")
        variants.append(("photo", Image.fromarray(arr, mode="L")))

        # 3. small digit padded into a wide frame
        small = Image.fromarray(digit, mode="L").resize((70, 70), Image.BILINEAR)
        frame = Image.new("L", (220, 120), 0)
        frame.paste(small, (75, 25))
        variants.append(("wide", frame))

        for kind, image in variants:
            name = f"{n:02d}-{index}-{kind}.png"
            image.save(out / "preproc" / "cases" / name)
            processed = preprocess_image(image)
            expected.extend(processed.astype("uint8").tobytes())
            case_probs = {}
            for key, model in models.items():
                batch = processed.reshape(1, 28, 28).astype("float32") / 255.0
                shape = model.input_shape
                rank = len(shape[0] if isinstance(shape, list) else shape)
                batch = batch[..., None] if rank == 4 else batch.reshape(1, -1)
                case_probs[key] = [float(v) for v in model.predict(batch, verbose=0)[0]]
            cases.append(
                {
                    "file": name,
                    "kind": kind,
                    "label": int(y_test[index]),
                    "probs": case_probs,
                }
            )

    (out / "preproc" / "cases.json").write_text(json.dumps(cases, indent=2) + "\n")
    (out / "preproc" / "expected.bin").write_bytes(bytes(expected))
    print(f"preprocessing cases: {len(cases)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
