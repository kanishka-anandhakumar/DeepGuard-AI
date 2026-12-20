"""Unit tests for the custom DeepGuard AI CNN architecture and Grad-CAM."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import tensorflow as tf

import config
from src.gradcam import generate_gradcam
from src.model import (
    build_cnn_model,
    get_architecture_details,
    get_last_conv_layer_name,
    load_trained_model,
)


def test_cnn_architecture_matches_specification() -> None:
    model = build_cnn_model(input_shape=config.INPUT_SHAPE)
    assert model.input_shape == (None, 128, 128, 3)
    assert model.output_shape == (None, 1)

    conv_layers = [l for l in model.layers if isinstance(l, tf.keras.layers.Conv2D)]
    assert [l.filters for l in conv_layers] == [32, 64, 128, 256]
    assert all(l.kernel_size == (3, 3) for l in conv_layers)

    pool_layers = [l for l in model.layers if isinstance(l, tf.keras.layers.MaxPooling2D)]
    assert len(pool_layers) == 3

    gap_layers = [l for l in model.layers if isinstance(l, tf.keras.layers.GlobalAveragePooling2D)]
    assert len(gap_layers) == 1

    dense_layers = [l for l in model.layers if isinstance(l, tf.keras.layers.Dense)]
    assert [l.units for l in dense_layers] == [128, 1]

    dropout_layers = [l for l in model.layers if isinstance(l, tf.keras.layers.Dropout)]
    assert len(dropout_layers) == 1
    assert np.isclose(dropout_layers[0].rate, 0.5)

    assert get_last_conv_layer_name(model) == "conv2d_block4"
    details = get_architecture_details(model)
    assert details["total_params"] > 0


def test_cnn_forward_pass_and_keras_roundtrip(tmp_path: Path) -> None:
    model = build_cnn_model(input_shape=config.INPUT_SHAPE)
    sample = np.random.rand(2, 128, 128, 3).astype(np.float32)
    preds = model.predict(sample, verbose=0)
    assert preds.shape == (2, 1)
    assert np.all((preds >= 0.0) & (preds <= 1.0))

    model_file = tmp_path / "fixture_cnn.keras"
    model.save(str(model_file))
    reloaded = load_trained_model(model_file)
    reloaded_preds = reloaded.predict(sample, verbose=0)
    np.testing.assert_allclose(preds, reloaded_preds, atol=1e-6)


def test_gradcam_generates_valid_heatmap_and_overlay() -> None:
    model = build_cnn_model(input_shape=config.INPUT_SHAPE)
    sample_input = np.random.rand(1, 128, 128, 3).astype(np.float32)
    display_img = (sample_input[0] * 255).astype(np.uint8)

    cam = generate_gradcam(
        model=model,
        model_input=sample_input,
        display_image_rgb=display_img,
        target_class="FAKE",
    )
    assert cam.heatmap_raw.ndim == 2
    assert cam.heatmap_resized.shape == (128, 128)
    assert cam.heatmap_colored.shape == (128, 128, 3)
    assert cam.overlay_image.shape == (128, 128, 3)
    assert cam.overlay_image.dtype == np.uint8
    assert float(cam.heatmap_raw.min()) >= 0.0
    assert float(cam.heatmap_raw.max()) <= 1.0
    assert cam.target_layer_name == "conv2d_block4"
