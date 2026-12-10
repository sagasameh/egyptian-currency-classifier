"""Gradio demo for the Egyptian banknote classifier.

    python app.py

The demo loads outputs/model.keras. On a Hugging Face Space the file sits next
to this script, so the default path works there too.
"""

from __future__ import annotations

from pathlib import Path

import gradio as gr
import numpy as np
import tensorflow as tf
from PIL import Image

IMG_SIZE = 224
MODEL_PATH = Path(__file__).parent / "model.keras"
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

model = tf.keras.models.load_model(MODEL_PATH)


def classify(image: Image.Image) -> dict[str, float]:
    prepared = np.asarray(image.convert("RGB").resize((IMG_SIZE, IMG_SIZE)), dtype="float32")[None, ...]
    probabilities = model.predict(prepared, verbose=0)[0]
    return {DISPLAY_NAMES[CLASS_NAMES[i]]: float(probabilities[i]) for i in np.argsort(probabilities)[::-1][:3]}


demo = gr.Interface(
    fn=classify,
    inputs=gr.Image(type="pil", label="Banknote photo"),
    outputs=gr.Label(num_top_classes=3, label="Prediction"),
    title="Egyptian banknote classifier",
    description=(
        "A CNN trained from scratch on nine Egyptian banknote classes. "
        "Test accuracy 87.2% and macro F1 0.88. Old and new 20 EGP notes are the pair it confuses most."
    ),
    examples=None,
)

if __name__ == "__main__":
    demo.launch()
