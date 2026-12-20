"""Integration tests for the DeepGuard AI inference backend."""

from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

import config
from src.model import build_cnn_model
from src.predict import DeepGuardPredictor
from src.preprocessing import preprocess_image
from src.utils import ModelNotFoundError


def _make_png_bytes(width: int = 128, height: int = 128) -> bytes:
    rng = np.random.default_rng(seed=7)
    arr = rng.integers(0, 255, size=(height, width, 3), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="PNG")
    return buf.getvalue()


def test_missing_model_raises_explicit_error(tmp_path: Path) -> None:
    predictor = DeepGuardPredictor(model_path=tmp_path / "nonexistent.keras")
    assert predictor.is_model_available() is False
    status = predictor.get_model_status()
    assert status["available"] is False

    with pytest.raises(ModelNotFoundError):
        predictor.predict(_make_png_bytes(), filename="sample.png")


def test_backend_prediction_matches_raw_model_output(tmp_path: Path) -> None:
    """Verify DeepGuardPredictor returns exact CNN probabilities (no hardcoding)."""
    model = build_cnn_model(input_shape=config.INPUT_SHAPE)
    fixture_model_path = tmp_path / "test_fixture.keras"
    model.save(str(fixture_model_path))

    image_bytes = _make_png_bytes(width=128, height=128)
    prep = preprocess_image(image_bytes, filename="fixture.png")
    expected_fake_prob = float(
        np.clip(model.predict(prep.model_input, verbose=0).reshape(-1)[0], 0.0, 1.0)
    )

    predictor = DeepGuardPredictor(model_path=fixture_model_path)
    result = predictor.predict(
        image_bytes,
        filename="fixture.png",
        threshold=0.50,
        use_face_crop=False,
        include_gradcam=True,
    )

    np.testing.assert_allclose(result.fake_probability, expected_fake_prob, atol=1e-6)
    np.testing.assert_allclose(
        result.real_probability + result.fake_probability, 1.0, atol=1e-6
    )
    expected_label = "FAKE" if expected_fake_prob >= 0.50 else "REAL"
    assert result.predicted_label == expected_label
    assert result.gradcam is not None
    assert result.gradcam.overlay_image.shape == (128, 128, 3)

    # Verify downloadable report serialization
    report_json = json.loads(result.to_report_json())
    assert report_json["predicted_label"] == expected_label
    assert "not calibrated" in report_json["disclaimer"].lower()
    report_txt = result.to_report_text()
    assert "DeepGuard AI" in report_txt
    assert expected_label in report_txt


def test_threshold_and_low_confidence_warning(tmp_path: Path) -> None:
    model = build_cnn_model(input_shape=config.INPUT_SHAPE)
    fixture_model_path = tmp_path / "test_fixture_thresh.keras"
    model.save(str(fixture_model_path))
    image_bytes = _make_png_bytes()

    predictor = DeepGuardPredictor(model_path=fixture_model_path)
    base = predictor.predict(image_bytes, use_face_crop=False, include_gradcam=False)

    # Force threshold well below P(fake) -> FAKE
    as_fake = predictor.predict(
        image_bytes,
        threshold=max(0.0, base.fake_probability - 0.3),
        use_face_crop=False,
        include_gradcam=False,
    )
    assert as_fake.predicted_label == "FAKE"

    # Force threshold right at P(fake) -> low-confidence warning triggered
    near = predictor.predict(
        image_bytes,
        threshold=base.fake_probability,
        low_confidence_margin=0.10,
        use_face_crop=False,
        include_gradcam=False,
    )
    assert near.is_low_confidence is True
    assert near.warning_message is not None
