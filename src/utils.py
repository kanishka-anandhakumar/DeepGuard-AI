"""Shared utilities, custom exceptions, logging, and I/O helpers for DeepGuard AI."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import random
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, Optional

import numpy as np

import config


class DeepGuardError(Exception):
    """Base exception for DeepGuard AI."""


class ImageValidationError(DeepGuardError):
    """Raised when an input image fails validation or cannot be decoded."""


class ModelNotFoundError(DeepGuardError):
    """Raised when a trained CNN model artifact is missing or unreadable."""


class DatasetNotFoundError(DeepGuardError):
    """Raised when required dataset directories or images are missing."""


class FaceDetectionError(DeepGuardError):
    """Raised when face detection cannot run or a required face is not found."""


def get_logger(name: str = "deepguard", level: int = logging.INFO) -> logging.Logger:
    """Create or retrieve a formatted console logger."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            fmt="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    logger.setLevel(level)
    return logger


def ensure_project_dirs() -> None:
    """Ensure all standard project directories exist."""
    dirs = [
        config.MODELS_DIR,
        config.OUTPUTS_DIR,
        config.TRAIN_DIR / "real",
        config.TRAIN_DIR / "fake",
        config.VAL_DIR / "real",
        config.VAL_DIR / "fake",
        config.TEST_DIR / "real",
        config.TEST_DIR / "fake",
    ]
    for directory in dirs:
        directory.mkdir(parents=True, exist_ok=True)


def set_global_seed(seed: int = config.RANDOM_SEED) -> None:
    """Set deterministic seeds across Python, NumPy, and TensorFlow (if imported)."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import tensorflow as tf

        tf.random.set_seed(seed)
    except Exception:
        # TensorFlow may be unavailable in pure utility tests.
        pass


def utc_now_iso() -> str:
    """Return the current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def save_json(data: Dict[str, Any], path: Path | str) -> Path:
    """Write a dictionary to a JSON file, creating parent directories if needed."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2, default=str)
    return target


def load_json(path: Path | str) -> Optional[Dict[str, Any]]:
    """Load a JSON file if it exists; otherwise return None."""
    target = Path(path)
    if not target.is_file():
        return None
    with target.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def sha256_file(path: Path | str, chunk_size: int = 65536) -> str:
    """Compute SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def format_bytes(num_bytes: int) -> str:
    """Format a byte count into a human-readable string."""
    size = float(max(num_bytes, 0))
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024.0 or unit == "GB":
            return f"{size:.2f} {unit}" if unit != "B" else f"{int(size)} B"
        size /= 1024.0
    return f"{num_bytes} B"


def count_images_in_dir(directory: Path | str) -> int:
    """Count supported image files directly inside a directory."""
    target = Path(directory)
    if not target.is_dir():
        return 0
    return sum(
        1
        for entry in target.iterdir()
        if entry.is_file() and entry.suffix.lower() in config.SUPPORTED_EXTENSIONS
    )


def list_images_recursive(
    directory: Path | str, extensions: Iterable[str] = config.SUPPORTED_EXTENSIONS
) -> list[Path]:
    """Return sorted list of image file paths recursively under directory."""
    target = Path(directory)
    if not target.is_dir():
        return []
    allowed = {ext.lower() for ext in extensions}
    return sorted(
        p for p in target.rglob("*") if p.is_file() and p.suffix.lower() in allowed
    )


def configure_tensorflow_runtime() -> Dict[str, Any]:
    """Configure GPU memory growth if GPUs exist and report available compute devices."""
    import tensorflow as tf

    gpus = tf.config.list_physical_devices("GPU")
    cpus = tf.config.list_physical_devices("CPU")
    memory_growth_enabled = []

    for gpu in gpus:
        try:
            tf.config.experimental.set_memory_growth(gpu, True)
            memory_growth_enabled.append(gpu.name)
        except Exception:
            pass

    return {
        "device_type": "GPU" if gpus else "CPU",
        "gpu_count": len(gpus),
        "gpu_names": [g.name for g in gpus],
        "cpu_count": len(cpus),
        "memory_growth_enabled": memory_growth_enabled,
        "tensorflow_version": tf.__version__,
    }
