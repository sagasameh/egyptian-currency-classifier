"""Classify a single banknote photo.

    python predict.py path/to/banknote.jpg --model outputs/model.keras
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import tensorflow as tf
from PIL import Image

IMG_SIZE = 224
CLASS_NAMES = ["1", "10", "10 (new)", "100", "20", "20 (new)", "200", "5", "50"]
DISPLAY_NAMES = {
    "1": "1 EGP",
    "5": "5 EGP",
    "10": "10 EGP",
    "10 (new)": "10 EGP (new)",
    "20": "20 EGP",
    "20 (new)": "20 EGP (new)",
    "50": "50 EGP",
    "100": "100 EGP",
    "200": "200 EGP",
}


def load_image(path: Path) -> np.ndarray:
    image = Image.open(path).convert("RGB").resize((IMG_SIZE, IMG_SIZE))
    return np.asarray(image, dtype="float32")[None, ...]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--model", type=Path, default=Path("outputs/model.keras"))
    parser.add_argument("--top", type=int, default=3)
    args = parser.parse_args()

    model = tf.keras.models.load_model(args.model)
    probabilities = model.predict(load_image(args.image), verbose=0)[0]

    for index in np.argsort(probabilities)[::-1][: args.top]:
        print(f"{DISPLAY_NAMES[CLASS_NAMES[index]]:<14} {probabilities[index]:.1%}")


if __name__ == "__main__":
    main()
