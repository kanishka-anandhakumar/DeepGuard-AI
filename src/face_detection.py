"""Optional OpenCV face detection, cropping, and multi-face handling."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

import config
from src.utils import FaceDetectionError

try:
    import cv2

    _CV2_AVAILABLE = True
except ImportError:  # pragma: no cover - surfaced explicitly when used
    cv2 = None  # type: ignore[assignment]
    _CV2_AVAILABLE = False


@dataclass
class FaceBox:
    """Bounding box for a detected face in pixel coordinates."""

    x: int
    y: int
    width: int
    height: int

    @property
    def area(self) -> int:
        return self.width * self.height

    def to_dict(self) -> Dict[str, int]:
        return {
            "x": int(self.x),
            "y": int(self.y),
            "width": int(self.width),
            "height": int(self.height),
            "area": int(self.area),
        }


@dataclass
class FaceDetectionResult:
    """Outcome of running face detection on an RGB image."""

    faces: List[FaceBox] = field(default_factory=list)
    selected_face_index: Optional[int] = None
    analysis_image: Optional[np.ndarray] = None
    annotated_image: Optional[np.ndarray] = None
    used_full_image: bool = True
    message: str = ""
    crop_bbox: Optional[Tuple[int, int, int, int]] = None

    @property
    def face_count(self) -> int:
        return len(self.faces)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "face_count": self.face_count,
            "selected_face_index": self.selected_face_index,
            "used_full_image": self.used_full_image,
            "crop_bbox": list(self.crop_bbox) if self.crop_bbox else None,
            "faces": [face.to_dict() for face in self.faces],
            "message": self.message,
        }


def is_opencv_available() -> bool:
    """Return True if OpenCV (cv2) is installed and importable."""
    return _CV2_AVAILABLE


def _require_cv2() -> None:
    if not _CV2_AVAILABLE or cv2 is None:
        raise FaceDetectionError(
            "OpenCV (cv2) is not installed. Install it with: "
            "pip install opencv-python-headless"
        )


def _load_haar_cascade():
    """Load OpenCV's bundled frontal-face Haar cascade classifier."""
    _require_cv2()
    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    cascade = cv2.CascadeClassifier(cascade_path)
    if cascade.empty():
        raise FaceDetectionError(
            f"Failed to load OpenCV Haar cascade from '{cascade_path}'."
        )
    return cascade


def detect_faces(
    rgb_image: np.ndarray,
    scale_factor: float = config.FACE_DETECT_SCALE_FACTOR,
    min_neighbors: int = config.FACE_DETECT_MIN_NEIGHBORS,
    min_size: Tuple[int, int] = config.FACE_DETECT_MIN_SIZE,
) -> List[FaceBox]:
    """Detect faces in an RGB image and return FaceBoxes sorted largest-first."""
    _require_cv2()
    cascade = _load_haar_cascade()
    gray = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2GRAY)
    gray = cv2.equalizeHist(gray)

    detections = cascade.detectMultiScale(
        gray,
        scaleFactor=scale_factor,
        minNeighbors=min_neighbors,
        minSize=min_size,
    )
    if len(detections) == 0:
        return []

    boxes = [
        FaceBox(x=int(x), y=int(y), width=int(w), height=int(h))
        for (x, y, w, h) in detections
    ]
    boxes.sort(key=lambda b: b.area, reverse=True)
    return boxes


def crop_face_with_margin(
    rgb_image: np.ndarray,
    face: FaceBox,
    margin_ratio: float = config.FACE_CROP_MARGIN_RATIO,
) -> Tuple[np.ndarray, Tuple[int, int, int, int]]:
    """Crop a detected face region expanded by margin_ratio, clamped to image bounds."""
    img_h, img_w = rgb_image.shape[:2]
    pad_x = int(face.width * margin_ratio)
    pad_y = int(face.height * margin_ratio)

    x1 = max(0, face.x - pad_x)
    y1 = max(0, face.y - pad_y)
    x2 = min(img_w, face.x + face.width + pad_x)
    y2 = min(img_h, face.y + face.height + pad_y)

    cropped = rgb_image[y1:y2, x1:x2].copy()
    return cropped, (x1, y1, x2, y2)


def draw_face_boxes(
    rgb_image: np.ndarray,
    faces: List[FaceBox],
    selected_index: Optional[int] = None,
) -> np.ndarray:
    """Return a copy of rgb_image annotated with detected face bounding boxes."""
    _require_cv2()
    canvas = rgb_image.copy()
    thickness = max(2, int(min(canvas.shape[:2]) / 220))
    font_scale = max(0.5, min(canvas.shape[:2]) / 750.0)

    for idx, face in enumerate(faces):
        is_selected = selected_index is not None and idx == selected_index
        color = (56, 189, 248) if is_selected else (139, 92, 246)  # RGB: cyan / violet
        cv2.rectangle(
            canvas,
            (face.x, face.y),
            (face.x + face.width, face.y + face.height),
            color,
            thickness,
        )
        label = f"Face {idx + 1}" + (" (selected)" if is_selected else "")
        text_y = max(20, face.y - 8)
        cv2.putText(
            canvas,
            label,
            (face.x, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            color,
            max(1, thickness - 1),
            cv2.LINE_AA,
        )
    return canvas


def prepare_face_region(
    rgb_image: np.ndarray,
    use_face_crop: bool = True,
    face_index: int = 0,
    require_face: bool = False,
    margin_ratio: float = config.FACE_CROP_MARGIN_RATIO,
) -> FaceDetectionResult:
    """Detect faces and return either the selected cropped face or the full image.

    - If ``use_face_crop=False``, the full image is preserved without discarding context.
    - If multiple faces are detected, ``face_index`` selects which face (0 = largest).
    - If no face is detected and ``require_face=False``, falls back gracefully to
      analyzing the full image with a clear informational message.
    """
    if not use_face_crop:
        return FaceDetectionResult(
            faces=[],
            selected_face_index=None,
            analysis_image=rgb_image.copy(),
            annotated_image=rgb_image.copy(),
            used_full_image=True,
            message="Full-image analysis mode selected (face cropping disabled).",
            crop_bbox=None,
        )

    if not is_opencv_available():
        if require_face:
            _require_cv2()
        return FaceDetectionResult(
            faces=[],
            selected_face_index=None,
            analysis_image=rgb_image.copy(),
            annotated_image=rgb_image.copy(),
            used_full_image=True,
            message=(
                "OpenCV is not installed; analyzing full image instead of cropping faces. "
                "Install opencv-python-headless to enable face detection."
            ),
            crop_bbox=None,
        )

    faces = detect_faces(rgb_image)
    if not faces:
        msg = (
            "No face detected in the image. "
            "Falling back to full-image analysis."
        )
        if require_face:
            raise FaceDetectionError(
                "No face detected in the uploaded image. "
                "Disable 'Crop Detected Face' to analyze the complete image instead."
            )
        return FaceDetectionResult(
            faces=[],
            selected_face_index=None,
            analysis_image=rgb_image.copy(),
            annotated_image=rgb_image.copy(),
            used_full_image=True,
            message=msg,
            crop_bbox=None,
        )

    clamped_index = max(0, min(face_index, len(faces) - 1))
    selected = faces[clamped_index]
    cropped, bbox = crop_face_with_margin(rgb_image, selected, margin_ratio=margin_ratio)
    annotated = draw_face_boxes(rgb_image, faces, selected_index=clamped_index)

    if len(faces) > 1:
        msg = (
            f"Detected {len(faces)} faces. Analyzing Face {clamped_index + 1} "
            f"(out of {len(faces)}, sorted largest-first). "
            "You can switch faces or choose full-image mode."
        )
    else:
        msg = "Detected 1 face and cropped with context margin for analysis."

    return FaceDetectionResult(
        faces=faces,
        selected_face_index=clamped_index,
        analysis_image=cropped,
        annotated_image=annotated,
        used_full_image=False,
        message=msg,
        crop_bbox=bbox,
    )
