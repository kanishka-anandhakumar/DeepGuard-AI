"""Image validation, decoding, resizing, normalization, and augmentation pipeline."""

from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO, Dict, Optional, Tuple, Union

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

import config
from src.utils import ImageValidationError, format_bytes

ImageInput = Union[str, Path, bytes, bytearray, BinaryIO, Image.Image, np.ndarray]

_PIL_FORMAT_TO_EXT = {
    "JPEG": ".jpg",
    "JPG": ".jpg",
    "PNG": ".png",
    "WEBP": ".webp",
}


@dataclass
class ImageMetadata:
    """Metadata extracted from a validated image."""

    filename: str
    image_format: str
    original_width: int
    original_height: int
    original_mode: str
    file_size_bytes: Optional[int]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "filename": self.filename,
            "format": self.image_format,
            "original_size": f"{self.original_width}x{self.original_height}",
            "original_width": self.original_width,
            "original_height": self.original_height,
            "original_mode": self.original_mode,
            "file_size_bytes": self.file_size_bytes,
            "file_size_human": (
                format_bytes(self.file_size_bytes)
                if self.file_size_bytes is not None
                else "N/A"
            ),
        }


@dataclass
class PreprocessedImage:
    """Container holding original RGB array, normalized model tensor, and metadata."""

    original_rgb: np.ndarray
    resized_rgb: np.ndarray
    model_input: np.ndarray
    metadata: ImageMetadata


def _validate_extension(filename: Optional[str]) -> None:
    """Ensure a filename's extension is in the supported set."""
    if not filename:
        return
    ext = Path(filename).suffix.lower()
    if ext not in config.SUPPORTED_EXTENSIONS:
        allowed = ", ".join(e.lstrip(".").upper() for e in config.SUPPORTED_EXTENSIONS)
        raise ImageValidationError(
            f"Unsupported file format '{ext or 'unknown'}'. "
            f"Allowed formats: {allowed}."
        )


def _validate_size(size_bytes: Optional[int]) -> None:
    """Ensure raw file size does not exceed configured limit or equal zero."""
    if size_bytes is None:
        return
    if size_bytes == 0:
        raise ImageValidationError("Uploaded file is empty (0 bytes).")
    if size_bytes > config.MAX_FILE_SIZE_BYTES:
        raise ImageValidationError(
            f"File size ({format_bytes(size_bytes)}) exceeds the maximum allowed "
            f"limit of {config.MAX_FILE_SIZE_MB:.1f} MB."
        )


def _validate_dimensions(width: int, height: int) -> None:
    """Ensure image dimensions fall within supported bounds."""
    if width < config.MIN_IMAGE_DIMENSION or height < config.MIN_IMAGE_DIMENSION:
        raise ImageValidationError(
            f"Image dimensions ({width}x{height}) are too small. "
            f"Minimum required: {config.MIN_IMAGE_DIMENSION}x{config.MIN_IMAGE_DIMENSION} pixels."
        )
    if width > config.MAX_IMAGE_DIMENSION or height > config.MAX_IMAGE_DIMENSION:
        raise ImageValidationError(
            f"Image dimensions ({width}x{height}) exceed the maximum allowed "
            f"resolution of {config.MAX_IMAGE_DIMENSION}x{config.MAX_IMAGE_DIMENSION} pixels."
        )


def _to_rgb_array(pil_image: Image.Image) -> np.ndarray:
    """Convert any PIL image cleanly to an 8-bit RGB NumPy array."""
    pil_image = ImageOps.exif_transpose(pil_image)
    if pil_image.mode in ("RGBA", "LA") or (
        pil_image.mode == "P" and "transparency" in pil_image.info
    ):
        rgba = pil_image.convert("RGBA")
        background = Image.new("RGBA", rgba.size, (0, 0, 0, 255))
        composited = Image.alpha_composite(background, rgba)
        rgb_image = composited.convert("RGB")
    elif pil_image.mode != "RGB":
        rgb_image = pil_image.convert("RGB")
    else:
        rgb_image = pil_image
    return np.asarray(rgb_image, dtype=np.uint8)


def load_and_validate_image(
    source: ImageInput, filename: Optional[str] = None
) -> Tuple[np.ndarray, ImageMetadata]:
    """Validate an image input from path, bytes, stream, PIL image, or array.

    Returns:
        Tuple of (rgb_uint8_array, ImageMetadata).

    Raises:
        ImageValidationError: If validation or decoding fails.
    """
    raw_bytes: Optional[bytes] = None
    inferred_name = filename or "uploaded_image"
    file_size: Optional[int] = None

    if isinstance(source, (str, Path)):
        path = Path(source)
        inferred_name = filename or path.name
        _validate_extension(inferred_name)
        if not path.is_file():
            raise ImageValidationError(f"Image file not found: {path}")
        file_size = path.stat().st_size
        _validate_size(file_size)
        raw_bytes = path.read_bytes()

    elif isinstance(source, (bytes, bytearray)):
        raw_bytes = bytes(source)
        file_size = len(raw_bytes)
        if filename:
            _validate_extension(filename)
        _validate_size(file_size)

    elif hasattr(source, "read"):
        inferred_name = filename or getattr(source, "name", inferred_name)
        if getattr(source, "name", None) or filename:
            _validate_extension(inferred_name)
        pos = source.tell() if hasattr(source, "tell") else None
        raw_bytes = source.read()
        if pos is not None and hasattr(source, "seek"):
            try:
                source.seek(pos)
            except Exception:
                pass
        if not isinstance(raw_bytes, (bytes, bytearray)):
            raise ImageValidationError("Image stream did not return bytes.")
        raw_bytes = bytes(raw_bytes)
        file_size = len(raw_bytes)
        _validate_size(file_size)

    elif isinstance(source, Image.Image):
        if filename:
            _validate_extension(filename)
        img_format = (source.format or "PNG").upper()
        if img_format not in _PIL_FORMAT_TO_EXT:
            allowed = ", ".join(_PIL_FORMAT_TO_EXT.keys())
            raise ImageValidationError(
                f"Unsupported image format '{img_format}'. Allowed: {allowed}."
            )
        width, height = source.size
        _validate_dimensions(width, height)
        rgb = _to_rgb_array(source)
        meta = ImageMetadata(
            filename=inferred_name,
            image_format=img_format,
            original_width=rgb.shape[1],
            original_height=rgb.shape[0],
            original_mode=source.mode,
            file_size_bytes=None,
        )
        return rgb, meta

    elif isinstance(source, np.ndarray):
        if source.ndim != 3 or source.shape[2] != 3:
            raise ImageValidationError(
                f"Expected an RGB NumPy array with shape (H, W, 3), got {source.shape}."
            )
        if source.size == 0:
            raise ImageValidationError("Input image array is empty.")
        height, width = source.shape[:2]
        _validate_dimensions(width, height)
        if source.dtype != np.uint8:
            arr = np.clip(source, 0, 255).astype(np.uint8)
        else:
            arr = source.copy()
        meta = ImageMetadata(
            filename=inferred_name,
            image_format="ARRAY",
            original_width=width,
            original_height=height,
            original_mode="RGB",
            file_size_bytes=arr.nbytes,
        )
        return arr, meta

    else:
        raise ImageValidationError(
            f"Unsupported image input type: {type(source).__name__}."
        )

    # Verify and decode raw bytes with Pillow
    try:
        with Image.open(io.BytesIO(raw_bytes)) as verifier:
            img_format = (verifier.format or "").upper()
            if img_format not in _PIL_FORMAT_TO_EXT:
                allowed = ", ".join(_PIL_FORMAT_TO_EXT.keys())
                raise ImageValidationError(
                    f"Unsupported or unrecognized image content format '{img_format or 'unknown'}'. "
                    f"Allowed formats: {allowed}."
                )
            width, height = verifier.size
            _validate_dimensions(width, height)
            verifier.verify()
    except ImageValidationError:
        raise
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        raise ImageValidationError(
            f"Image file '{inferred_name}' appears corrupted or invalid: {exc}"
        ) from exc

    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            original_mode = img.mode
            img.load()
            rgb_array = _to_rgb_array(img)
    except Exception as exc:
        raise ImageValidationError(
            f"Failed to decode image '{inferred_name}': {exc}"
        ) from exc

    meta = ImageMetadata(
        filename=inferred_name,
        image_format=img_format,
        original_width=rgb_array.shape[1],
        original_height=rgb_array.shape[0],
        original_mode=original_mode,
        file_size_bytes=file_size,
    )
    return rgb_array, meta


def is_valid_image_file(path: Union[str, Path]) -> Tuple[bool, Optional[str]]:
    """Return (is_valid, error_message) for an image file on disk."""
    try:
        load_and_validate_image(path)
        return True, None
    except ImageValidationError as exc:
        return False, str(exc)


def resize_image(
    rgb_array: np.ndarray, target_size: Tuple[int, int] = config.IMAGE_SIZE
) -> np.ndarray:
    """Resize an RGB uint8 NumPy array to target_size (width, height)."""
    pil_img = Image.fromarray(rgb_array)
    resized = pil_img.resize(target_size, Image.Resampling.BILINEAR)
    return np.asarray(resized, dtype=np.uint8)


def normalize_image(rgb_array: np.ndarray) -> np.ndarray:
    """Normalize pixel values from [0, 255] to float32 [0.0, 1.0]."""
    arr = rgb_array.astype(np.float32) / config.NORMALIZATION_DIVISOR
    return np.clip(arr, 0.0, 1.0)


def preprocess_array(
    rgb_array: np.ndarray, target_size: Tuple[int, int] = config.IMAGE_SIZE
) -> Tuple[np.ndarray, np.ndarray]:
    """Resize and normalize an RGB image array for CNN inference.

    Uses ``tf.image.resize(..., method="bilinear")`` to match the exact
    resampling behavior of ``src/dataset_loader.py`` (preventing train/inference
    anti-aliasing skew on high-frequency manipulation artifacts).

    Returns:
        (resized_uint8, batched_float32) with batched shape (1, H, W, 3).
    """
    target_w, target_h = target_size
    try:
        import tensorflow as tf

        tensor = tf.cast(rgb_array, tf.float32)
        resized_t = tf.image.resize(tensor, [target_h, target_w], method="bilinear")
        normalized = tf.clip_by_value(
            resized_t / config.NORMALIZATION_DIVISOR, 0.0, 1.0
        ).numpy().astype(np.float32)
        resized = np.clip(resized_t.numpy(), 0, 255).astype(np.uint8)
    except Exception:
        resized = resize_image(rgb_array, target_size=target_size)
        normalized = normalize_image(resized)
    batched = np.expand_dims(normalized, axis=0)
    return resized, batched


def preprocess_image(
    source: ImageInput,
    filename: Optional[str] = None,
    target_size: Tuple[int, int] = config.IMAGE_SIZE,
) -> PreprocessedImage:
    """Full preprocessing pipeline: validate -> decode RGB -> resize -> normalize."""
    original_rgb, metadata = load_and_validate_image(source, filename=filename)
    resized_rgb, model_input = preprocess_array(original_rgb, target_size=target_size)
    return PreprocessedImage(
        original_rgb=original_rgb,
        resized_rgb=resized_rgb,
        model_input=model_input,
        metadata=metadata,
    )


def build_augmentation_layer(name: str = "data_augmentation"):
    """Build a Keras preprocessing augmentation layer for training data only.

    Includes horizontal flip, small rotation, zoom, and brightness variation.
    Expects float32 inputs normalized to [0.0, 1.0].
    """
    import tensorflow as tf

    layers = []
    if config.AUG_HORIZONTAL_FLIP:
        layers.append(tf.keras.layers.RandomFlip("horizontal"))
    if config.AUG_ROTATION_FACTOR > 0:
        layers.append(
            tf.keras.layers.RandomRotation(
                factor=config.AUG_ROTATION_FACTOR, fill_mode="reflect"
            )
        )
    if config.AUG_ZOOM_FACTOR > 0:
        layers.append(
            tf.keras.layers.RandomZoom(
                height_factor=(-config.AUG_ZOOM_FACTOR, config.AUG_ZOOM_FACTOR),
                width_factor=(-config.AUG_ZOOM_FACTOR, config.AUG_ZOOM_FACTOR),
                fill_mode="reflect",
            )
        )
    if config.AUG_BRIGHTNESS_DELTA > 0:
        layers.append(
            tf.keras.layers.RandomBrightness(
                factor=(-config.AUG_BRIGHTNESS_DELTA, config.AUG_BRIGHTNESS_DELTA),
                value_range=(0.0, 1.0),
            )
        )
    return tf.keras.Sequential(layers, name=name)
