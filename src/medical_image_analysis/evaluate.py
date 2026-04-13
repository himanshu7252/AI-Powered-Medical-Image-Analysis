from __future__ import annotations

import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix

from .config import AppConfig
from .data import build_datasets
from .predict import load_model
from .utils import save_json, set_seed
from .visualize import plot_confusion_matrix, save_prediction_grid


def evaluate_from_config(config: AppConfig) -> dict[str, str | dict]:
    config.ensure_directories()
    set_seed(config.data.seed)

    model_path = config.resolve_model_path()
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model file not found at {model_path}. Train the model before evaluation."
        )

    datasets = build_datasets(config)
    model = load_model(model_path)

    raw_metrics = model.evaluate(datasets.test, verbose=0, return_dict=True)
    probabilities = model.predict(datasets.test, verbose=0).ravel()
    predictions = (probabilities >= 0.5).astype(int)
    true_labels = np.concatenate(
        [labels.numpy().ravel().astype(int) for _, labels in datasets.test], axis=0
    )

    matrix = confusion_matrix(true_labels, predictions)
    report = classification_report(
        true_labels,
        predictions,
        target_names=datasets.class_names,
        output_dict=True,
        zero_division=0,
    )

    sample_images, sample_labels = next(iter(datasets.test))
    sample_scores = model.predict(sample_images, verbose=0).ravel()
    save_prediction_grid(
        images=sample_images.numpy(),
        labels=sample_labels.numpy().ravel(),
        scores=sample_scores,
        class_names=datasets.class_names,
        output_path=config.prediction_grid_path,
    )
    plot_confusion_matrix(matrix, datasets.class_names, config.confusion_matrix_path)

    evaluation_report = {
        "model_path": model_path,
        "metrics": raw_metrics,
        "confusion_matrix": matrix.tolist(),
        "classification_report": report,
    }
    save_json(evaluation_report, config.metrics_path)

    return {
        "message": "Evaluation completed successfully.",
        "model_path": str(model_path),
        "metrics_path": str(config.metrics_path),
        "confusion_matrix_path": str(config.confusion_matrix_path),
        "prediction_grid_path": str(config.prediction_grid_path),
        "metrics": raw_metrics,
    }
