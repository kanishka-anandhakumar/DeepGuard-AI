"""Grad-CAM explainability module for DeepGuard AI CNN predictions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import matplotlib
import numpy as np
import tensorflow as tf
from PIL import Image

import config
from src.model import get_last_conv_layer_name

GRADCAM_DISCLAIMER = (
    "Grad-CAM highlights image regions that most influenced the CNN's prediction "
    "(model attention). It is an interpretability aid — NOT definitive forensic proof "
    "that a region was manipulated or authentic."
)


@dataclass
class GradCAMResult:
    """Generated Grad-CAM heatmap, blended overlay, and target metadata."""

    heatmap_raw: np.ndarray        # float32 [0, 1] at conv feature resolution
    heatmap_resized: np.ndarray    # float32 [0, 1] at display image resolution
    heatmap_colored: np.ndarray    # uint8 RGB colorized heatmap
    overlay_image: np.ndarray      # uint8 RGB blended onto input image
    target_layer_name: str
    explained_class: str           # "FAKE" or "REAL"
    explanation_note: str = GRADCAM_DISCLAIMER


def compute_gradcam_heatmap(
    model: tf.keras.Model,
    model_input: np.ndarray,
    last_conv_layer_name: Optional[str] = None,
    target_class: str = "FAKE",
) -> tuple[np.ndarray, str]:
    """Compute a normalized Grad-CAM heatmap for a single preprocessed image batch.

    Args:
        model: Trained Keras Functional CNN model.
        model_input: Float32 tensor of shape (1, H, W, 3) normalized to [0, 1].
        last_conv_layer_name: Optional explicit conv layer name.
        target_class: "FAKE" explains P(fake); "REAL" explains 1 - P(fake).

    Returns:
        Tuple of (heatmap_2d_float32_in_0_1, resolved_layer_name).
    """
    layer_name = last_conv_layer_name or get_last_conv_layer_name(model)
    target_layer = model.get_layer(layer_name)

    grad_model = tf.keras.Model(
        inputs=model.inputs,
        outputs=[target_layer.output, model.output],
    )

    input_tensor = tf.cast(model_input, tf.float32)
    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(input_tensor, training=False)
        fake_score = predictions[:, 0]
        score = fake_score if target_class.upper() == "FAKE" else (1.0 - fake_score)

    grads = tape.gradient(score, conv_outputs)
    if grads is None:
        return np.zeros((conv_outputs.shape[1], conv_outputs.shape[2]), dtype=np.float32), layer_name

    # Global average pooling over spatial dimensions -> channel importance weights
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    conv_map = conv_outputs[0]
    heatmap = conv_map @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)

    # ReLU to retain only positive influence on the target class score
    heatmap = tf.maximum(heatmap, 0.0)
    max_val = tf.reduce_max(heatmap)
    if float(max_val) > 1e-8:
        heatmap = heatmap / max_val
    else:
        heatmap = tf.zeros_like(heatmap)

    return heatmap.numpy().astype(np.float32), layer_name


def colorize_heatmap(
    heatmap_01: np.ndarray,
    colormap_name: str = config.GRADCAM_COLORMAP,
) -> np.ndarray:
    """Convert a [0, 1] 2D heatmap into an uint8 RGB image using Matplotlib colormap."""
    cmap = matplotlib.colormaps[colormap_name]
    rgba = cmap(np.clip(heatmap_01, 0.0, 1.0))
    return (rgba[..., :3] * 255.0).astype(np.uint8)


def overlay_heatmap_on_image(
    rgb_image: np.ndarray,
    heatmap_01: np.ndarray,
    alpha: float = config.GRADCAM_ALPHA,
    colormap_name: str = config.GRADCAM_COLORMAP,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Resize heatmap to match rgb_image and blend them smoothly."""
    h, w = rgb_image.shape[:2]
    hm_uint8 = (np.clip(heatmap_01, 0.0, 1.0) * 255.0).astype(np.uint8)
    hm_resized_pil = Image.fromarray(hm_uint8).resize(
        (w, h), Image.Resampling.BILINEAR
    )
    heatmap_resized = np.asarray(hm_resized_pil, dtype=np.float32) / 255.0
    colored = colorize_heatmap(heatmap_resized, colormap_name=colormap_name)

    base = rgb_image.astype(np.float32)
    blended = base * (1.0 - alpha) + colored.astype(np.float32) * alpha
    overlay = np.clip(blended, 0, 255).astype(np.uint8)
    return heatmap_resized, colored, overlay


def generate_gradcam(
    model: tf.keras.Model,
    model_input: np.ndarray,
    display_image_rgb: np.ndarray,
    target_class: str = "FAKE",
    last_conv_layer_name: Optional[str] = None,
    alpha: float = config.GRADCAM_ALPHA,
    colormap_name: str = config.GRADCAM_COLORMAP,
) -> GradCAMResult:
    """Compute Grad-CAM and overlay it onto the supplied RGB display image."""
    heatmap_raw, layer_name = compute_gradcam_heatmap(
        model=model,
        model_input=model_input,
        last_conv_layer_name=last_conv_layer_name,
        target_class=target_class,
    )
    heatmap_resized, heatmap_colored, overlay = overlay_heatmap_on_image(
        rgb_image=display_image_rgb,
        heatmap_01=heatmap_raw,
        alpha=alpha,
        colormap_name=colormap_name,
    )
    return GradCAMResult(
        heatmap_raw=heatmap_raw,
        heatmap_resized=heatmap_resized,
        heatmap_colored=heatmap_colored,
        overlay_image=overlay,
        target_layer_name=layer_name,
        explained_class=target_class.upper(),
        explanation_note=GRADCAM_DISCLAIMER,
    )
