from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .config import AppConfig
from .utils import count_files, save_json


@dataclass
class DatasetBundle:
    train: "tf.data.Dataset"
    val: "tf.data.Dataset"
    test: "tf.data.Dataset"
    class_names: list[str]
    summary: dict[str, dict[str, int]]
    class_weights: dict[int, float]


def validate_dataset_structure(dataset_dir: Path, class_names: tuple[str, ...]) -> None:
    required_splits = ("train", "test")
    missing_paths: list[str] = []

    for split in required_splits:
        for class_name in class_names:
            split_path = dataset_dir / split / class_name
            if not split_path.exists():
                missing_paths.append(str(split_path))

    if missing_paths:
        formatted = "\n".join(missing_paths)
        raise FileNotFoundError(
            "Dataset structure is incomplete. Missing paths:\n"
            f"{formatted}\n\nExpected structure:\n"
            "dataset_root/train/NORMAL\n"
            "dataset_root/train/PNEUMONIA\n"
            "dataset_root/test/NORMAL\n"
            "dataset_root/test/PNEUMONIA"
        )


def build_dataset_summary(
    dataset_dir: Path, class_names: tuple[str, ...]
) -> dict[str, dict[str, int]]:
    summary: dict[str, dict[str, int]] = {}
    for split_name in ("train", "val", "test"):
        split_path = dataset_dir / split_name
        if not split_path.exists():
            continue
        summary[split_name] = {
            class_name: count_files(split_path / class_name) for class_name in class_names
        }
    return summary


def compute_class_weights(train_dir: Path, class_names: tuple[str, ...]) -> dict[int, float]:
    counts = [count_files(train_dir / class_name) for class_name in class_names]
    total = sum(counts)
    num_classes = len(class_names)

    weights: dict[int, float] = {}
    for index, count in enumerate(counts):
        weights[index] = total / (num_classes * max(count, 1))
    return weights


def _make_dataset(
    directory: Path,
    config: AppConfig,
    shuffle: bool,
    validation_split: float | None = None,
    subset: str | None = None,
):
    import tensorflow as tf

    kwargs = {
        "directory": str(directory),
        "labels": "inferred",
        "label_mode": "binary",
        "class_names": list(config.data.class_names),
        "color_mode": "rgb",
        "image_size": config.data.image_size,
        "batch_size": config.data.batch_size,
        "shuffle": shuffle,
        "seed": config.data.seed,
    }
    if validation_split is not None:
        kwargs["validation_split"] = validation_split
        kwargs["subset"] = subset

    dataset = tf.keras.utils.image_dataset_from_directory(**kwargs)
    return dataset.prefetch(buffer_size=tf.data.AUTOTUNE)


def build_datasets(config: AppConfig) -> DatasetBundle:
    dataset_dir = config.data.dataset_dir
    validate_dataset_structure(dataset_dir, config.data.class_names)

    summary = build_dataset_summary(dataset_dir, config.data.class_names)
    save_json(summary, config.dataset_summary_path)

    train_dir = dataset_dir / "train"
    val_dir = dataset_dir / "val"
    test_dir = dataset_dir / "test"

    if val_dir.exists():
        train_dataset = _make_dataset(train_dir, config, shuffle=True)
        val_dataset = _make_dataset(val_dir, config, shuffle=False)
    else:
        train_dataset = _make_dataset(
            train_dir,
            config,
            shuffle=True,
            validation_split=0.2,
            subset="training",
        )
        val_dataset = _make_dataset(
            train_dir,
            config,
            shuffle=False,
            validation_split=0.2,
            subset="validation",
        )

    test_dataset = _make_dataset(test_dir, config, shuffle=False)

    return DatasetBundle(
        train=train_dataset,
        val=val_dataset,
        test=test_dataset,
        class_names=list(config.data.class_names),
        summary=summary,
        class_weights=compute_class_weights(train_dir, config.data.class_names),
    )
