"""Model, training, and image preprocessing for handwritten digit recognition.

TensorFlow is imported lazily so that utilities and the UI can still show a
useful error when the optional ML dependency is not installed.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL_PATH = ROOT / "models" / "digit_recognition_model.h5"
BEST_MODEL_PATH = ROOT / "outputs" / "best_digit_model.h5"


def _keras():
    """Return Keras, with an actionable error instead of an import traceback."""
    try:
        from tensorflow import keras
        return keras
    except ImportError as exc:
        raise RuntimeError(
            "TensorFlow is required for prediction or training. "
            "Install the project dependencies with: python -m pip install -r requirements.txt"
        ) from exc


def preprocess_array(image: Any) -> np.ndarray:
    """Convert a grayscale image to the model's (1, 28, 28, 1) input format.

    The digit is cropped, padded into a square, resized with Pillow, and
    normalized to MNIST's white-on-black convention. Accepts a file path or a
    numpy/Pillow image. Keeping this in one place prevents UI and batch tests
    from making different preprocessing assumptions.
    """
    try:
        from PIL import Image, ImageOps
    except ImportError as exc:
        raise RuntimeError("Pillow is required to process images.") from exc

    if isinstance(image, (str, Path)):
        pil = Image.open(image)
    elif isinstance(image, Image.Image):
        pil = image.copy()
    else:
        array = np.asarray(image)
        if array.ndim == 3:
            array = array[..., :3].mean(axis=2)
        if array.ndim != 2:
            raise ValueError("Image must be a 2-D grayscale image or a file path.")
        pil = Image.fromarray(np.clip(array, 0, 255).astype("uint8"))

    gray = pil.convert("L")
    # Normalize polarity before finding the ink bounding box.
    if np.asarray(gray).mean() > 127:
        gray = ImageOps.invert(gray)
    ink = np.asarray(gray)
    ys, xs = np.where(ink > 20)
    if len(xs):
        gray = gray.crop((xs.min(), ys.min(), xs.max() + 1, ys.max() + 1))
        side = max(gray.size) + 12
        canvas = Image.new("L", (side, side), 0)
        canvas.paste(gray, ((side - gray.width) // 2, (side - gray.height) // 2))
        gray = canvas
    gray = gray.resize((28, 28), Image.Resampling.LANCZOS)
    return (np.asarray(gray, dtype="float32") / 255.0)[None, ..., None]


class DigitRecognitionModel:
    """Small facade around a Keras digit classifier."""

    def __init__(self, model_path: str | Path | None = None):
        self.model = None
        self.history = None
        self.model_path = Path(model_path) if model_path else DEFAULT_MODEL_PATH
        self.x_test = self.y_test = None

    def build_cnn_model(self):
        keras = _keras()
        from tensorflow.keras import layers
        model = keras.Sequential([
            keras.Input(shape=(28, 28, 1)),
            layers.Conv2D(32, 3, activation="relu"),
            layers.BatchNormalization(),
            layers.Conv2D(32, 3, activation="relu"),
            layers.MaxPooling2D(), layers.Dropout(0.25),
            layers.Conv2D(64, 3, activation="relu"),
            layers.BatchNormalization(), layers.MaxPooling2D(),
            layers.Dropout(0.25), layers.Flatten(),
            layers.Dense(128, activation="relu"), layers.Dropout(0.4),
            layers.Dense(10, activation="softmax"),
        ])
        model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
        self.model = model
        return model

    def load_model(self, filepath: str | Path | None = None):
        path = Path(filepath) if filepath else self.model_path
        if not path.is_file():
            raise FileNotFoundError(f"Model not found: {path}")
        self.model = _keras().models.load_model(path)
        self.model_path = path
        return self.model

    def load_and_preprocess_data(self):
        keras = _keras()
        (x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()
        self.x_train = x_train.astype("float32")[..., None] / 255.0
        self.y_train, self.x_test, self.y_test = y_train, x_test.astype("float32")[..., None] / 255.0, y_test
        return self.x_train, self.y_train, self.x_test, self.y_test

    def train_model(self, epochs=15, batch_size=128, output_path: str | Path = BEST_MODEL_PATH):
        if self.model is None:
            raise ValueError("Build a model before training.")
        if self.x_train is None:
            self.load_and_preprocess_data()
        keras = _keras()
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        callbacks = [keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=3, restore_best_weights=True),
                     keras.callbacks.ModelCheckpoint(output_path, monitor="val_accuracy", save_best_only=True)]
        self.history = self.model.fit(self.x_train, self.y_train, validation_split=0.1,
                                      epochs=epochs, batch_size=batch_size, callbacks=callbacks)
        return self.history

    def predict_digit(self, image):
        if self.model is None:
            self.load_model()
        batch = image if np.asarray(image).shape == (1, 28, 28, 1) else preprocess_array(image)
        probabilities = np.asarray(self.model.predict(batch, verbose=0))[0]
        digit = int(np.argmax(probabilities))
        return digit, float(probabilities[digit])

    def save_model(self, filepath: str | Path | None = None):
        if self.model is None:
            raise ValueError("There is no model to save.")
        path = Path(filepath) if filepath else self.model_path
        path.parent.mkdir(parents=True, exist_ok=True)
        self.model.save(path)
        return path


def main():
    """Explicit training entry point; importing this module never starts training."""
    recognizer = DigitRecognitionModel()
    recognizer.load_and_preprocess_data()
    recognizer.build_cnn_model()
    recognizer.train_model()
    recognizer.save_model()
    return recognizer


if __name__ == "__main__":
    main()
