from __future__ import annotations

import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


def plot_training_history(history: dict[str, list[float]], output_path: Path) -> None:
    metric_pairs = [
        ("loss", "val_loss"),
        ("accuracy", "val_accuracy"),
        ("precision", "val_precision"),
        ("recall", "val_recall"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    axes = axes.flatten()

    for axis, (train_key, val_key) in zip(axes, metric_pairs):
        if train_key in history:
            axis.plot(history[train_key], label=train_key)
        if val_key in history:
            axis.plot(history[val_key], label=val_key)
        axis.set_title(train_key.replace("_", " ").title())
        axis.set_xlabel("Epoch")
        axis.legend()
        axis.grid(alpha=0.2)

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def plot_confusion_matrix(
    confusion_matrix: np.ndarray,
    class_names: list[str],
    output_path: Path,
) -> None:
    fig, axis = plt.subplots(figsize=(6, 5))
    image = axis.imshow(confusion_matrix, cmap="Blues")
    fig.colorbar(image, ax=axis)

    axis.set_xticks(range(len(class_names)))
    axis.set_yticks(range(len(class_names)))
    axis.set_xticklabels(class_names)
    axis.set_yticklabels(class_names)
    axis.set_xlabel("Predicted label")
    axis.set_ylabel("True label")
    axis.set_title("Confusion Matrix")

    threshold = confusion_matrix.max() / 2 if confusion_matrix.size else 0
    for row in range(confusion_matrix.shape[0]):
        for col in range(confusion_matrix.shape[1]):
            value = confusion_matrix[row, col]
            axis.text(
                col,
                row,
                str(value),
                ha="center",
                va="center",
                color="white" if value > threshold else "black",
            )

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def save_prediction_grid(
    images: np.ndarray,
    labels: np.ndarray,
    scores: np.ndarray,
    class_names: list[str],
    output_path: Path,
    max_items: int = 9,
) -> None:
    total_items = min(max_items, len(images))
    grid_size = math.ceil(math.sqrt(total_items))

    fig, axes = plt.subplots(grid_size, grid_size, figsize=(10, 10))
    axes = np.array(axes).reshape(-1)

    for index, axis in enumerate(axes):
        axis.axis("off")
        if index >= total_items:
            continue

        image = np.clip(images[index], 0, 255).astype(np.uint8)
        predicted_index = int(scores[index] >= 0.5)
        true_index = int(labels[index])
        predicted_label = class_names[predicted_index]
        true_label = class_names[true_index]
        confidence = scores[index] if predicted_index == 1 else 1 - scores[index]

        axis.imshow(image.squeeze(), cmap="gray" if image.shape[-1] == 1 else None)
        axis.set_title(
            f"Pred: {predicted_label}\nTrue: {true_label}\nConf: {confidence:.2f}",
            fontsize=9,
        )

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200)
    plt.close(fig)
