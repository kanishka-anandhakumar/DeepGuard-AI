"""Central configuration for DeepGuard AI."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Tuple

# ---------------------------------------------------------------------------
# Project Paths
# ---------------------------------------------------------------------------
BASE_DIR: Path = Path(__file__).resolve().parent
DATASET_DIR: Path = Path(os.getenv("DEEPGUARD_DATASET_DIR", str(BASE_DIR / "dataset")))
RAW_DATASET_DIR: Path = Path(os.getenv("DEEPGUARD_RAW_DIR", str(BASE_DIR / "raw_dataset")))
MODELS_DIR: Path = Path(os.getenv("DEEPGUARD_MODELS_DIR", str(BASE_DIR / "models")))
OUTPUTS_DIR: Path = Path(os.getenv("DEEPGUARD_OUTPUTS_DIR", str(BASE_DIR / "outputs")))

TRAIN_DIR: Path = DATASET_DIR / "train"
VAL_DIR: Path = DATASET_DIR / "validation"
TEST_DIR: Path = DATASET_DIR / "test"

DEFAULT_MODEL_PATH: Path = Path(
    os.getenv("DEEPGUARD_MODEL_PATH", str(MODELS_DIR / "deepguard_cnn.keras"))
)
TRAINING_HISTORY_PATH: Path = OUTPUTS_DIR / "training_history.json"
TRAINING_STATE_PATH: Path = OUTPUTS_DIR / "training_state.json"
TRAINING_CURVES_PATH: Path = OUTPUTS_DIR / "training_curves.png"
DATASET_STATS_PATH: Path = OUTPUTS_DIR / "dataset_stats.json"
DATASET_DISTRIBUTION_PATH: Path = OUTPUTS_DIR / "dataset_distribution.png"
DATASET_SAMPLES_PATH: Path = OUTPUTS_DIR / "dataset_samples.png"
EVALUATION_REPORT_PATH: Path = OUTPUTS_DIR / "evaluation_report.json"
CLASSIFICATION_REPORT_PATH: Path = OUTPUTS_DIR / "classification_report.txt"
CONFUSION_MATRIX_PATH: Path = OUTPUTS_DIR / "confusion_matrix.png"
ROC_CURVE_PATH: Path = OUTPUTS_DIR / "roc_curve.png"
ERROR_ANALYSIS_PATH: Path = OUTPUTS_DIR / "error_analysis.png"
SPLIT_MANIFEST_PATH: Path = OUTPUTS_DIR / "split_manifest.json"
MODEL_METADATA_PATH: Path = MODELS_DIR / "model_metadata.json"

# ---------------------------------------------------------------------------
# Classes & Label Mapping
# Binary sigmoid output represents P(fake): 0 = real, 1 = fake.
# ---------------------------------------------------------------------------
CLASS_NAMES: Tuple[str, str] = ("real", "fake")
REAL_LABEL: int = 0
FAKE_LABEL: int = 1
LABEL_TO_INDEX = {"real": REAL_LABEL, "fake": FAKE_LABEL}
INDEX_TO_LABEL = {REAL_LABEL: "REAL", FAKE_LABEL: "FAKE"}

# ---------------------------------------------------------------------------
# Image Validation & Preprocessing
# ---------------------------------------------------------------------------
IMAGE_HEIGHT: int = int(os.getenv("DEEPGUARD_IMAGE_SIZE", "128"))
IMAGE_WIDTH: int = int(os.getenv("DEEPGUARD_IMAGE_SIZE", "128"))
IMAGE_CHANNELS: int = 3
IMAGE_SIZE: Tuple[int, int] = (IMAGE_WIDTH, IMAGE_HEIGHT)
INPUT_SHAPE: Tuple[int, int, int] = (IMAGE_HEIGHT, IMAGE_WIDTH, IMAGE_CHANNELS)

SUPPORTED_EXTENSIONS: Tuple[str, ...] = (".jpg", ".jpeg", ".png", ".webp")
SUPPORTED_MIME_TYPES: Tuple[str, ...] = (
    "image/jpeg",
    "image/jpg",
    "image/png",
    "image/webp",
)
MAX_FILE_SIZE_MB: float = float(os.getenv("DEEPGUARD_MAX_FILE_MB", "10.0"))
MAX_FILE_SIZE_BYTES: int = int(MAX_FILE_SIZE_MB * 1024 * 1024)
MIN_IMAGE_DIMENSION: int = 32
MAX_IMAGE_DIMENSION: int = 8192
NORMALIZATION_DIVISOR: float = 255.0

# ---------------------------------------------------------------------------
# Face Detection (OpenCV Haar Cascade)
# ---------------------------------------------------------------------------
FACE_DETECT_SCALE_FACTOR: float = 1.1
FACE_DETECT_MIN_NEIGHBORS: int = 5
FACE_DETECT_MIN_SIZE: Tuple[int, int] = (40, 40)
FACE_CROP_MARGIN_RATIO: float = 0.25  # Expand bounding box to retain forehead/jaw context

# ---------------------------------------------------------------------------
# Dataset Split
# ---------------------------------------------------------------------------
TRAIN_SPLIT_RATIO: float = 0.70
VAL_SPLIT_RATIO: float = 0.15
TEST_SPLIT_RATIO: float = 0.15
RANDOM_SEED: int = 42

# ---------------------------------------------------------------------------
# Data Augmentation (applied strictly to training data)
# ---------------------------------------------------------------------------
AUG_HORIZONTAL_FLIP: bool = True
AUG_ROTATION_FACTOR: float = 0.04      # ~ +/- 14 degrees
AUG_ZOOM_FACTOR: float = 0.10          # +/- 10% zoom
AUG_BRIGHTNESS_DELTA: float = 0.15     # +/- 15% brightness variation

# ---------------------------------------------------------------------------
# CNN Architecture & Training Hyperparameters
# ---------------------------------------------------------------------------
CONV_FILTERS: Tuple[int, ...] = (32, 64, 128, 256)
CONV_KERNEL_SIZE: Tuple[int, int] = (3, 3)
POOL_SIZE: Tuple[int, int] = (2, 2)
DENSE_UNITS: int = 128
DROPOUT_RATE: float = 0.5
LAST_CONV_LAYER_NAME: str = "conv2d_block4"

DEFAULT_EPOCHS: int = int(os.getenv("DEEPGUARD_EPOCHS", "35"))
DEFAULT_BATCH_SIZE: int = int(os.getenv("DEEPGUARD_BATCH_SIZE", "32"))
DEFAULT_LEARNING_RATE: float = float(os.getenv("DEEPGUARD_LR", "0.001"))

EARLY_STOPPING_PATIENCE: int = 12
EARLY_STOPPING_MIN_DELTA: float = 1e-4
REDUCE_LR_FACTOR: float = 0.5
REDUCE_LR_PATIENCE: int = 6
REDUCE_LR_MIN_LR: float = 1e-6

# ---------------------------------------------------------------------------
# Prediction & Decision Thresholds
# ---------------------------------------------------------------------------
CLASSIFICATION_THRESHOLD: float = float(os.getenv("DEEPGUARD_THRESHOLD", "0.50"))
LOW_CONFIDENCE_MARGIN: float = 0.15  # Warn when |P(fake) - threshold| < margin

# ---------------------------------------------------------------------------
# Grad-CAM Visualization
# ---------------------------------------------------------------------------
GRADCAM_ALPHA: float = 0.40
GRADCAM_COLORMAP: str = "jet"
