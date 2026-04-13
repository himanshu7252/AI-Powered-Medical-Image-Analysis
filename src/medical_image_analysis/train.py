from __future__ import annotations

import tensorflow as tf

from .config import AppConfig
from .data import build_datasets
from .model import build_compiled_model
from .utils import save_json, set_seed
from .visualize import plot_training_history


def _build_callbacks(config: AppConfig) -> list[tf.keras.callbacks.Callback]:
    return [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(config.best_model_path),
            monitor="val_accuracy",
            mode="max",
            save_best_only=True,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=3,
            restore_best_weights=True,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=2,
            min_lr=1e-6,
        ),
    ]


def train_from_config(config: AppConfig) -> dict[str, str]:
    config.ensure_directories()
    set_seed(config.data.seed)

    datasets = build_datasets(config)
    model = build_compiled_model(config)

    history = model.fit(
        datasets.train,
        validation_data=datasets.val,
        epochs=config.model.epochs,
        class_weight=datasets.class_weights,
        callbacks=_build_callbacks(config),
        verbose=1,
    )

    model.save(config.model_path)
    plot_training_history(history.history, config.training_curve_path)

    training_report = {
        "model_type": config.model.model_type,
        "epochs": config.model.epochs,
        "history": history.history,
        "dataset_summary": datasets.summary,
        "class_weights": datasets.class_weights,
        "saved_model_path": config.model_path,
        "best_model_path": config.best_model_path,
    }
    save_json(training_report, config.history_path)

    return {
        "message": "Training completed successfully.",
        "saved_model_path": str(config.model_path),
        "best_model_path": str(config.best_model_path),
        "history_path": str(config.history_path),
        "training_curve_path": str(config.training_curve_path),
    }
