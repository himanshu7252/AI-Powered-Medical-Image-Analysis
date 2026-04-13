from __future__ import annotations

import tensorflow as tf

from .config import AppConfig


def _augmentation_layers() -> tf.keras.Sequential:
    return tf.keras.Sequential(
        [
            tf.keras.layers.RandomFlip("horizontal"),
            tf.keras.layers.RandomRotation(0.05),
            tf.keras.layers.RandomZoom(0.1),
        ],
        name="augmentation",
    )


def build_simple_cnn(config: AppConfig) -> tf.keras.Model:
    inputs = tf.keras.Input(shape=config.input_shape, name="image")
    x = _augmentation_layers()(inputs)
    x = tf.keras.layers.Rescaling(1.0 / 255.0)(x)
    x = tf.keras.layers.Conv2D(32, (3, 3), activation="relu")(x)
    x = tf.keras.layers.MaxPooling2D()(x)
    x = tf.keras.layers.Conv2D(64, (3, 3), activation="relu")(x)
    x = tf.keras.layers.MaxPooling2D()(x)
    x = tf.keras.layers.Conv2D(128, (3, 3), activation="relu")(x)
    x = tf.keras.layers.MaxPooling2D()(x)
    x = tf.keras.layers.Flatten()(x)
    x = tf.keras.layers.Dense(config.model.dense_units, activation="relu")(x)
    x = tf.keras.layers.Dropout(config.model.dropout_rate)(x)
    outputs = tf.keras.layers.Dense(1, activation="sigmoid", name="prediction")(x)
    return tf.keras.Model(inputs=inputs, outputs=outputs, name="simple_cnn")


def build_mobilenetv2(config: AppConfig) -> tf.keras.Model:
    base_model = tf.keras.applications.MobileNetV2(
        input_shape=config.input_shape,
        include_top=False,
        weights="imagenet",
    )
    base_model.trainable = config.model.fine_tune

    if config.model.fine_tune:
        for layer in base_model.layers[: config.model.fine_tune_at]:
            layer.trainable = False

    inputs = tf.keras.Input(shape=config.input_shape, name="image")
    x = _augmentation_layers()(inputs)
    x = tf.keras.layers.Lambda(
        tf.keras.applications.mobilenet_v2.preprocess_input,
        name="mobilenetv2_preprocess",
    )(x)
    x = base_model(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dense(config.model.dense_units, activation="relu")(x)
    x = tf.keras.layers.Dropout(config.model.dropout_rate)(x)
    outputs = tf.keras.layers.Dense(1, activation="sigmoid", name="prediction")(x)
    return tf.keras.Model(inputs=inputs, outputs=outputs, name="mobilenetv2_binary")


def compile_model(model: tf.keras.Model, config: AppConfig) -> tf.keras.Model:
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=config.model.learning_rate),
        loss="binary_crossentropy",
        metrics=[
            tf.keras.metrics.BinaryAccuracy(name="accuracy"),
            tf.keras.metrics.Precision(name="precision"),
            tf.keras.metrics.Recall(name="recall"),
            tf.keras.metrics.AUC(name="auc"),
        ],
    )
    return model


def build_compiled_model(config: AppConfig) -> tf.keras.Model:
    if config.model.model_type == "simple_cnn":
        model = build_simple_cnn(config)
    else:
        model = build_mobilenetv2(config)
    return compile_model(model, config)
