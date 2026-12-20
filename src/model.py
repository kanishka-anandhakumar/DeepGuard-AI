"""Custom CNN architecture, compilation, persistence, and metadata helpers."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import tensorflow as tf

import config
from src.utils import ModelNotFoundError, save_json, utc_now_iso


def build_cnn_model(
    input_shape: Tuple[int, int, int] = config.INPUT_SHAPE,
    conv_filters: Tuple[int, ...] = config.CONV_FILTERS,
    kernel_size: Tuple[int, int] = config.CONV_KERNEL_SIZE,
    pool_size: Tuple[int, int] = config.POOL_SIZE,
    dense_units: int = config.DENSE_UNITS,
    dropout_rate: float = config.DROPOUT_RATE,
    learning_rate: float = config.DEFAULT_LEARNING_RATE,
    compile_model_flag: bool = True,
) -> tf.keras.Model:
    """Build the DeepGuard AI custom CNN from scratch using the Keras Functional API.

    Default Architecture:
        Input: 128x128x3
        Conv2D(32, 3x3, ReLU) -> MaxPooling2D(2x2)
        Conv2D(64, 3x3, ReLU) -> MaxPooling2D(2x2)
        Conv2D(128, 3x3, ReLU) -> MaxPooling2D(2x2)
        Conv2D(256, 3x3, ReLU)  [Grad-CAM target layer: 'conv2d_block4']
        GlobalAveragePooling2D
        Dense(128, ReLU)
        Dropout(0.5)
        Dense(1, Sigmoid)       [outputs P(fake)]
    """
    inputs = tf.keras.layers.Input(shape=input_shape, name="input_image")
    x = inputs

    num_blocks = len(conv_filters)
    for idx, filters in enumerate(conv_filters, start=1):
        layer_name = f"conv2d_block{idx}"
        x = tf.keras.layers.Conv2D(
            filters=filters,
            kernel_size=kernel_size,
            activation="relu",
            padding="same",
            name=layer_name,
        )(x)
        # Apply MaxPooling2D after all blocks except the final convolutional block
        if idx < num_blocks:
            x = tf.keras.layers.MaxPooling2D(
                pool_size=pool_size, name=f"maxpool_block{idx}"
            )(x)

    x = tf.keras.layers.GlobalAveragePooling2D(name="global_avg_pool")(x)
    x = tf.keras.layers.Dense(dense_units, activation="relu", name="dense_features")(x)
    x = tf.keras.layers.Dropout(dropout_rate, name="dropout")(x)
    outputs = tf.keras.layers.Dense(1, activation="sigmoid", name="output_fake_prob")(x)

    model = tf.keras.Model(inputs=inputs, outputs=outputs, name="DeepGuardCNN")
    if compile_model_flag:
        compile_model(model, learning_rate=learning_rate)
    return model


def build_mobilenetv2_model(
    input_shape: Tuple[int, int, int] = config.INPUT_SHAPE,
    dense_units: int = config.DENSE_UNITS,
    dropout_rate: float = 0.35,
    learning_rate: float = config.DEFAULT_LEARNING_RATE,
    weights: Optional[str] = "imagenet",
    trainable_backbone: bool = False,
    compile_model_flag: bool = True,
) -> tf.keras.Model:
    """Build a MobileNetV2 transfer-learning binary classifier for real vs. AI/deepfake.

    Embeds ``Rescaling(2.0, offset=-1.0)`` inside the graph so callers continue
    supplying ``[0, 1]`` RGB tensors identically to the custom CNN.
    """
    inputs = tf.keras.layers.Input(shape=input_shape, name="input_image")
    rescaled = tf.keras.layers.Rescaling(
        scale=2.0, offset=-1.0, name="mobilenet_rescale"
    )(inputs)
    base_model = tf.keras.applications.MobileNetV2(
        include_top=False,
        weights=weights,
        input_shape=input_shape,
        input_tensor=rescaled,
    )
    base_model.trainable = trainable_backbone

    x = tf.keras.layers.GlobalAveragePooling2D(name="global_avg_pool")(base_model.output)
    x = tf.keras.layers.Dropout(dropout_rate, name="dropout_head1")(x)
    x = tf.keras.layers.Dense(dense_units, activation="relu", name="dense_features")(x)
    x = tf.keras.layers.Dropout(dropout_rate, name="dropout_head2")(x)
    outputs = tf.keras.layers.Dense(1, activation="sigmoid", name="output_fake_prob")(x)

    model = tf.keras.Model(inputs=inputs, outputs=outputs, name="DeepGuardMobileNetV2")
    if compile_model_flag:
        compile_model(model, learning_rate=learning_rate)
    return model


def build_model(
    arch: str = "custom_cnn",
    input_shape: Tuple[int, int, int] = config.INPUT_SHAPE,
    learning_rate: float = config.DEFAULT_LEARNING_RATE,
    compile_model_flag: bool = True,
) -> tf.keras.Model:
    """Factory returning either the custom CNN or the MobileNetV2 backbone."""
    key = arch.strip().lower()
    if key in ("custom_cnn", "cnn"):
        return build_cnn_model(
            input_shape=input_shape,
            learning_rate=learning_rate,
            compile_model_flag=compile_model_flag,
        )
    if key in ("mobilenetv2", "mobilenet"):
        return build_mobilenetv2_model(
            input_shape=input_shape,
            learning_rate=learning_rate,
            compile_model_flag=compile_model_flag,
        )
    raise ValueError(f"Unsupported architecture '{arch}'. Choose 'custom_cnn' or 'mobilenetv2'.")


def compile_model(
    model: tf.keras.Model, learning_rate: float = config.DEFAULT_LEARNING_RATE
) -> tf.keras.Model:
    """Compile model with binary cross-entropy, Adam optimizer, and core metrics."""
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss=tf.keras.losses.BinaryCrossentropy(),
        metrics=[
            tf.keras.metrics.BinaryAccuracy(name="accuracy"),
            tf.keras.metrics.Precision(name="precision"),
            tf.keras.metrics.Recall(name="recall"),
            tf.keras.metrics.AUC(name="auc"),
        ],
    )
    return model


def get_last_conv_layer_name(model: tf.keras.Model) -> str:
    """Return the name of the last Conv2D layer for Grad-CAM."""
    for layer in model.layers:
        if layer.name == config.LAST_CONV_LAYER_NAME and isinstance(
            layer, tf.keras.layers.Conv2D
        ):
            return layer.name
    for layer in reversed(model.layers):
        if isinstance(layer, tf.keras.layers.Conv2D):
            return layer.name
    raise ValueError("Model does not contain any Conv2D layer suitable for Grad-CAM.")


def get_model_summary_text(model: tf.keras.Model) -> str:
    """Capture Keras model.summary() output as a plain string."""
    buf = io.StringIO()
    model.summary(print_fn=lambda line: buf.write(line + "\n"))
    return buf.getvalue()


def get_architecture_details(model: tf.keras.Model) -> Dict[str, Any]:
    """Return structured layer details and parameter counts for dashboards/reports."""
    layers_info: List[Dict[str, Any]] = []
    for layer in model.layers:
        try:
            output_shape = str(layer.output.shape)
        except Exception:
            output_shape = "N/A"
        layers_info.append(
            {
                "name": layer.name,
                "type": layer.__class__.__name__,
                "output_shape": output_shape,
                "params": int(layer.count_params()),
            }
        )

    trainable_params = int(
        sum(tf.keras.backend.count_params(w) for w in model.trainable_weights)
    )
    non_trainable_params = int(
        sum(tf.keras.backend.count_params(w) for w in model.non_trainable_weights)
    )
    return {
        "model_name": model.name,
        "input_shape": list(model.input_shape[1:]) if model.input_shape else list(config.INPUT_SHAPE),
        "total_params": int(model.count_params()),
        "trainable_params": trainable_params,
        "non_trainable_params": non_trainable_params,
        "last_conv_layer": get_last_conv_layer_name(model),
        "layers": layers_info,
    }


def load_trained_model(
    model_path: Path | str = config.DEFAULT_MODEL_PATH,
) -> tf.keras.Model:
    """Load a saved .keras CNN model with clear error messages if missing."""
    path = Path(model_path)
    if not path.is_file():
        raise ModelNotFoundError(
            f"Trained model file not found at '{path}'. "
            "Prepare your dataset and run training first:\n"
            "  python -m src.train --epochs 25 --batch-size 32"
        )
    try:
        model = tf.keras.models.load_model(str(path))
    except Exception as exc:
        raise ModelNotFoundError(
            f"Failed to load model from '{path}': {exc}"
        ) from exc
    return model


def save_model_metadata(
    model: tf.keras.Model,
    model_path: Optional[Path | str] = None,
    extra: Optional[Dict[str, Any]] = None,
    metadata_path: Optional[Path | str] = None,
) -> Path:
    """Persist structured model architecture and training metadata to JSON."""
    resolved_model_path = Path(model_path) if model_path is not None else config.DEFAULT_MODEL_PATH
    resolved_meta_path = Path(metadata_path) if metadata_path is not None else config.MODEL_METADATA_PATH
    payload: Dict[str, Any] = {
        "saved_at_utc": utc_now_iso(),
        "model_path": str(resolved_model_path),
        "class_mapping": config.LABEL_TO_INDEX,
        "classification_threshold": config.CLASSIFICATION_THRESHOLD,
        "architecture": get_architecture_details(model),
    }
    if extra:
        payload.update(extra)
    return save_json(payload, resolved_meta_path)
