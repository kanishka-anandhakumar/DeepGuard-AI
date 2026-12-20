"""Unit tests for image validation, preprocessing, dataset checks, and face detection."""

from __future__ import annotations

import io
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from PIL import Image

import config
from src.dataset_loader import is_dataset_ready, organize_dataset
from src.face_detection import FaceBox, prepare_face_region
from src.preprocessing import (
    load_and_validate_image,
    preprocess_image,
)
from src.utils import DatasetNotFoundError, FaceDetectionError, ImageValidationError


def _make_image_bytes(
    fmt: str = "PNG", size: tuple[int, int] = (160, 160), mode: str = "RGB"
) -> bytes:
    arr = np.random.randint(0, 255, size=(size[1], size[0], 3), dtype=np.uint8)
    img = Image.fromarray(arr, mode="RGB")
    if mode != "RGB":
        img = img.convert(mode)
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return buf.getvalue()


@pytest.mark.parametrize(
    ("ext", "pil_fmt", "mode"),
    [
        (".jpg", "JPEG", "RGB"),
        (".jpeg", "JPEG", "RGB"),
        (".png", "PNG", "RGB"),
        (".png", "PNG", "RGBA"),
        (".png", "PNG", "L"),
        (".webp", "WEBP", "RGB"),
    ],
)
def test_valid_images_preprocess_to_expected_tensor(
    ext: str, pil_fmt: str, mode: str
) -> None:
    raw = _make_image_bytes(fmt=pil_fmt, size=(180, 140), mode=mode)
    result = preprocess_image(raw, filename=f"sample{ext}")
    assert result.original_rgb.shape == (140, 180, 3)
    assert result.resized_rgb.shape == (config.IMAGE_HEIGHT, config.IMAGE_WIDTH, 3)
    assert result.model_input.shape == (1, config.IMAGE_HEIGHT, config.IMAGE_WIDTH, 3)
    assert result.model_input.dtype == np.float32
    assert float(result.model_input.min()) >= 0.0
    assert float(result.model_input.max()) <= 1.0


def test_corrupted_image_bytes_raise_validation_error() -> None:
    with pytest.raises(ImageValidationError):
        load_and_validate_image(b"not-a-valid-image-payload", filename="broken.jpg")


def test_truncated_png_raises_validation_error() -> None:
    good = _make_image_bytes(fmt="PNG", size=(128, 128))
    truncated = good[: len(good) // 3]
    with pytest.raises(ImageValidationError):
        load_and_validate_image(truncated, filename="truncated.png")


def test_unsupported_extension_raises_validation_error() -> None:
    raw = _make_image_bytes(fmt="BMP", size=(128, 128))
    with pytest.raises(ImageValidationError):
        load_and_validate_image(raw, filename="image.bmp")


def test_spoofed_extension_raises_validation_error() -> None:
    with pytest.raises(ImageValidationError):
        load_and_validate_image(b"plain text pretending to be jpeg", filename="fake.jpg")


def test_empty_bytes_raises_validation_error() -> None:
    with pytest.raises(ImageValidationError):
        load_and_validate_image(b"", filename="empty.png")


def test_oversized_file_raises_validation_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(config, "MAX_FILE_SIZE_BYTES", 1024)
    raw = _make_image_bytes(fmt="PNG", size=(128, 128))
    assert len(raw) > 1024
    with pytest.raises(ImageValidationError, match="exceeds"):
        load_and_validate_image(raw, filename="too_big.png")


def test_undersized_image_raises_validation_error() -> None:
    raw = _make_image_bytes(fmt="PNG", size=(16, 16))
    with pytest.raises(ImageValidationError, match="too small"):
        load_and_validate_image(raw, filename="tiny.png")


def test_missing_dataset_detected_and_raises(tmp_path: Path) -> None:
    empty_ds = tmp_path / "empty_dataset"
    ready, msg = is_dataset_ready(empty_ds)
    assert ready is False
    assert "Empty folders" in msg

    with pytest.raises(DatasetNotFoundError):
        organize_dataset(raw_dir=tmp_path / "does_not_exist", dataset_dir=empty_ds)


def test_full_image_mode_preserves_original() -> None:
    img = np.zeros((200, 240, 3), dtype=np.uint8)
    res = prepare_face_region(img, use_face_crop=False)
    assert res.used_full_image is True
    assert res.analysis_image is not None
    assert res.analysis_image.shape == (200, 240, 3)


def test_no_face_graceful_fallback_and_strict_mode() -> None:
    img = np.zeros((200, 200, 3), dtype=np.uint8)
    with (
        patch("src.face_detection.is_opencv_available", return_value=True),
        patch("src.face_detection.detect_faces", return_value=[]),
    ):
        fallback = prepare_face_region(img, use_face_crop=True, require_face=False)
        assert fallback.used_full_image is True
        assert fallback.face_count == 0
        assert "No face detected" in fallback.message

        with pytest.raises(FaceDetectionError):
            prepare_face_region(img, use_face_crop=True, require_face=True)


def test_multiple_faces_selection() -> None:
    img = np.full((300, 400, 3), 120, dtype=np.uint8)
    boxes = [
        FaceBox(x=20, y=40, width=120, height=120),
        FaceBox(x=240, y=60, width=80, height=80),
    ]

    def _fake_draw(canvas, faces, selected_index=None):
        return canvas.copy()

    with (
        patch("src.face_detection.is_opencv_available", return_value=True),
        patch("src.face_detection.detect_faces", return_value=boxes),
        patch("src.face_detection.draw_face_boxes", side_effect=_fake_draw),
    ):
        res_second = prepare_face_region(img, use_face_crop=True, face_index=1)
        assert res_second.used_full_image is False
        assert res_second.face_count == 2
        assert res_second.selected_face_index == 1
        assert "2 faces" in res_second.message
        assert res_second.analysis_image is not None
        assert res_second.analysis_image.shape[0] >= 80
        assert res_second.analysis_image.shape[1] >= 80
