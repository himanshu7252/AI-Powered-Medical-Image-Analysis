from __future__ import annotations

from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow.keras.applications.mobilenet_v2 import (
    preprocess_input as mobilenetv2_preprocess_input,
)

from .config import AppConfig


def _load_custom_objects() -> dict[str, object]:
    return {"preprocess_input": mobilenetv2_preprocess_input}


def load_model(model_path: str | Path) -> tf.keras.Model:
    resolved_path = Path(model_path).resolve()
    if not resolved_path.exists():
        raise FileNotFoundError(
            f"Model file not found at {resolved_path}. Train the model before prediction."
        )
    return tf.keras.models.load_model(
        resolved_path,
        custom_objects=_load_custom_objects(),
    )


def load_image_for_inference(
    image_path: str | Path, image_size: tuple[int, int]
) -> np.ndarray:
    resolved_path = Path(image_path).resolve()
    image = tf.keras.utils.load_img(
        resolved_path,
        color_mode="rgb",
        target_size=image_size,
    )
    array = tf.keras.utils.img_to_array(image)
    return np.expand_dims(array, axis=0)


def predict_with_model(
    model: tf.keras.Model,
    image_path: str | Path,
    config: AppConfig,
) -> dict[str, str | float]:
    image_batch = load_image_for_inference(image_path, config.data.image_size)
    probability = float(model.predict(image_batch, verbose=0)[0][0])
    predicted_index = int(probability >= 0.5)
    predicted_label = config.data.class_names[predicted_index]
    confidence = probability if predicted_index == 1 else 1 - probability

    return {
        "image_path": str(Path(image_path).resolve()),
        "predicted_class": predicted_label,
        "confidence": round(confidence, 4),
        "pneumonia_probability": round(probability, 4),
    }


def predict_image(
    image_path: str | Path,
    model_path: str | Path,
    config: AppConfig | None = None,
) -> dict[str, str | float]:
    config = config or AppConfig()
    model = load_model(model_path)
    return predict_with_model(model, image_path, config)
