"""Train the Egyptian banknote classifier.

Reproduces the pipeline behind the results in README.md: a small CNN trained
from scratch on 224x224 photos of nine Egyptian banknote classes.

    python train.py --data-dir /path/to/dataset

The data directory must contain train/, valid/ and test/ subfolders, each with
one folder per class, as published in the Kaggle "Egyptian New Currency 2023"
dataset.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.utils.class_weight import compute_class_weight

IMG_SIZE = 224

# Sorted folder order from the dataset. The order matters: label index i is
# CLASS_NAMES[i], and app.py and predict.py must use the same list.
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True, type=Path, help="folder with train/, valid/ and test/")
    parser.add_argument("--epochs", type=int, default=60, help="upper bound; early stopping usually ends it sooner")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    return parser.parse_args()


def build_model(num_classes: int = len(CLASS_NAMES)) -> tf.keras.Model:
    """The same architecture as the original notebook, in Keras 3 form."""
    return tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=(IMG_SIZE, IMG_SIZE, 3)),
            tf.keras.layers.Rescaling(1.0 / 255),
            # Keras preprocessing layers run only while training, so these are
            # no-ops during evaluate() and predict().
            tf.keras.layers.RandomRotation(0.06),
            tf.keras.layers.RandomZoom(0.1),
            tf.keras.layers.RandomTranslation(0.1, 0.1),
            tf.keras.layers.Conv2D(32, 3, activation="relu"),
            tf.keras.layers.MaxPooling2D(),
            tf.keras.layers.Conv2D(64, 3, activation="relu"),
            tf.keras.layers.MaxPooling2D(),
            tf.keras.layers.Conv2D(128, 3, activation="relu"),
            tf.keras.layers.MaxPooling2D(),
            tf.keras.layers.Flatten(),
            tf.keras.layers.Dense(128, activation="relu"),
            tf.keras.layers.Dropout(0.3),
            tf.keras.layers.Dense(num_classes, activation="softmax"),
        ],
        name="egyptian_banknote_cnn",
    )


def load_split(split_dir: Path, batch_size: int, shuffle: bool) -> tf.data.Dataset:
    dataset = tf.keras.utils.image_dataset_from_directory(
        split_dir,
        labels="inferred",
        label_mode="sparse",
        class_names=CLASS_NAMES,
        image_size=(IMG_SIZE, IMG_SIZE),
        batch_size=batch_size,
        shuffle=shuffle,
        seed=42,
    )
    return dataset.prefetch(tf.data.AUTOTUNE)


def class_weights_from_disk(train_dir: Path) -> dict[int, float]:
    counts = []
    for name in CLASS_NAMES:
        counts.append(sum(1 for _ in (train_dir / name).iterdir()))
    labels = np.repeat(np.arange(len(CLASS_NAMES)), counts)
    weights = compute_class_weight(class_weight="balanced", classes=np.arange(len(CLASS_NAMES)), y=labels)
    return dict(enumerate(weights))


def main() -> None:
    args = parse_args()
    data_dir = args.data_dir
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)

    train_ds = load_split(data_dir / "train", args.batch_size, shuffle=True)
    val_ds = load_split(data_dir / "valid", args.batch_size, shuffle=False)
    test_ds = load_split(data_dir / "test", args.batch_size, shuffle=False)

    model = build_model()
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    model.summary()

    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=5, restore_best_weights=True),
        tf.keras.callbacks.ModelCheckpoint(out / "model.keras", monitor="val_accuracy", save_best_only=True),
    ]

    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.epochs,
        class_weight=class_weights_from_disk(data_dir / "train"),
        callbacks=callbacks,
    )

    loss, accuracy = model.evaluate(test_ds, verbose=0)
    probabilities = model.predict(test_ds, verbose=0)
    y_pred = np.argmax(probabilities, axis=1)
    y_true = np.concatenate([labels.numpy() for _, labels in test_ds]).astype(int)

    report = classification_report(
        y_true,
        y_pred,
        labels=list(range(len(CLASS_NAMES))),
        target_names=[DISPLAY_NAMES[name] for name in CLASS_NAMES],
        digits=2,
        zero_division=0,
    )
    print(report)

    (out / "metrics.json").write_text(
        json.dumps(
            {
                "test_loss": loss,
                "test_accuracy": accuracy,
                "classification_report": report,
                "class_names": CLASS_NAMES,
            },
            indent=2,
        )
    )

    matrix = confusion_matrix(y_true, y_pred, labels=list(range(len(CLASS_NAMES))))
    plt.figure(figsize=(9, 7))
    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=[DISPLAY_NAMES[name] for name in CLASS_NAMES],
        yticklabels=[DISPLAY_NAMES[name] for name in CLASS_NAMES],
    )
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("Egyptian banknote classifier, confusion matrix")
    plt.tight_layout()
    plt.savefig(out / "confusion_matrix.png", dpi=150)
    print(f"Saved model, metrics and confusion matrix to {out.resolve()}")


if __name__ == "__main__":
    main()
