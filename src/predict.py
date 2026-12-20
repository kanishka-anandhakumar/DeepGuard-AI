"""Real CNN inference backend combining validation, face detection, prediction, and Grad-CAM."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import tensorflow as tf

import config
from src.face_detection import FaceDetectionResult, prepare_face_region
from src.gradcam import GRADCAM_DISCLAIMER, GradCAMResult, generate_gradcam
from src.model import load_trained_model
from src.preprocessing import (
    ImageInput,
    ImageMetadata,
    preprocess_array,
    preprocess_image,
)
from src.utils import ModelNotFoundError, load_json, utc_now_iso

AUTHENTICITY_DISCLAIMER = (
    "These scores are raw CNN sigmoid probabilities, not calibrated authenticity "
    "confidence values. DeepGuard AI is an analytical aid and NOT a forensic "
    "authenticity certificate."
)


@dataclass
class PredictionResult:
    """Structured result returned by the DeepGuard AI inference backend."""

    timestamp_utc: str
    predicted_label: str              # "REAL" or "FAKE"
    fake_probability: float           # Raw sigmoid output P(fake)
    real_probability: float           # 1.0 - P(fake)
    threshold: float
    is_low_confidence: bool
    warning_message: Optional[str]
    disclaimer: str
    metadata: ImageMetadata
    face_result: FaceDetectionResult
    original_image: np.ndarray
    analysis_image: np.ndarray        # Cropped face or full image fed to CNN
    gradcam: Optional[GradCAMResult]
    model_path: str
    model_input_shape: tuple[int, int, int]

    def to_dict(self) -> Dict[str, Any]:
        """Serialize prediction details (excluding raw image arrays) for logs/reports."""
        return {
            "timestamp_utc": self.timestamp_utc,
            "predicted_label": self.predicted_label,
            "fake_probability": round(self.fake_probability, 6),
            "real_probability": round(self.real_probability, 6),
            "fake_probability_pct": round(self.fake_probability * 100.0, 2),
            "real_probability_pct": round(self.real_probability * 100.0, 2),
            "classification_threshold": self.threshold,
            "is_low_confidence": self.is_low_confidence,
            "warning_message": self.warning_message,
            "disclaimer": self.disclaimer,
            "gradcam_disclaimer": GRADCAM_DISCLAIMER,
            "gradcam_layer": self.gradcam.target_layer_name if self.gradcam else None,
            "gradcam_explained_class": self.gradcam.explained_class if self.gradcam else None,
            "image_metadata": self.metadata.to_dict(),
            "face_detection": self.face_result.to_dict(),
            "model_path": self.model_path,
            "model_input_shape": list(self.model_input_shape),
        }

    def to_report_json(self) -> str:
        """Format prediction result as pretty JSON for download."""
        return json.dumps(self.to_dict(), indent=2)

    def to_report_text(self) -> str:
        """Format a readable plain-text prediction report for download."""
        lines = [
            "============================================================",
            " DeepGuard AI — Deepfake Image Analysis Report",
            "============================================================",
            f"Timestamp (UTC)      : {self.timestamp_utc}",
            f"Filename             : {self.metadata.filename}",
            f"Image Format         : {self.metadata.image_format}",
            f"Original Dimensions  : {self.metadata.original_width}x{self.metadata.original_height}",
            f"Predicted Class      : {self.predicted_label}",
            f"Fake Probability     : {self.fake_probability * 100:.2f}% ({self.fake_probability:.6f})",
            f"Real Probability     : {self.real_probability * 100:.2f}% ({self.real_probability:.6f})",
            f"Decision Threshold   : {self.threshold:.2f} (FAKE if P(fake) >= threshold)",
            f"Low-Confidence Flag  : {'YES' if self.is_low_confidence else 'NO'}",
            f"Face Detection Mode  : {'Full Image' if self.face_result.used_full_image else 'Cropped Face'}",
            f"Faces Detected       : {self.face_result.face_count}",
            f"Face Note            : {self.face_result.message}",
            f"Model Artifact       : {self.model_path}",
            f"Grad-CAM Layer       : {self.gradcam.target_layer_name if self.gradcam else 'N/A'}",
            "",
        ]
        if self.warning_message:
            lines.append(f"WARNING: {self.warning_message}")
            lines.append("")
        lines.extend(
            [
                "IMPORTANT DISCLAIMERS:",
                f"- {self.disclaimer}",
                f"- {GRADCAM_DISCLAIMER}",
                "============================================================",
            ]
        )
        return "\n".join(lines)


class DeepGuardPredictor:
    """Lazy-loading inference service backed strictly by a real trained Keras CNN."""

    def __init__(self, model_path: Path | str = config.DEFAULT_MODEL_PATH) -> None:
        self.model_path = Path(model_path)
        self._model: Optional[tf.keras.Model] = None
        self._model_mtime: Optional[float] = None

    def is_model_available(self) -> bool:
        """Return True iff a model file currently exists at model_path."""
        return self.model_path.is_file()

    def get_model_status(self) -> Dict[str, Any]:
        """Return diagnostic information about the configured model artifact."""
        exists = self.is_model_available()
        metadata = load_json(config.MODEL_METADATA_PATH) if exists else None
        return {
            "available": exists,
            "model_path": str(self.model_path),
            "size_bytes": self.model_path.stat().st_size if exists else 0,
            "metadata": metadata,
            "message": (
                f"Trained model loaded from {self.model_path.name}"
                if exists
                else (
                    f"No trained model found at '{self.model_path}'. "
                    "Prepare your dataset and run training to enable real inference."
                )
            ),
        }

    def load_model(self, force_reload: bool = False) -> tf.keras.Model:
        """Load the trained model into memory, reloading automatically if file changed."""
        if not self.model_path.is_file():
            self._model = None
            self._model_mtime = None
            raise ModelNotFoundError(
                f"Trained model not found at '{self.model_path}'. "
                "Please train the CNN first using:\n"
                "  python -m src.train --epochs 25 --batch-size 32"
            )
        current_mtime = self.model_path.stat().st_mtime
        if force_reload or self._model is None or self._model_mtime != current_mtime:
            self._model = load_trained_model(self.model_path)
            self._model_mtime = current_mtime
        return self._model

    def predict(
        self,
        image_source: ImageInput,
        filename: Optional[str] = None,
        threshold: float = config.CLASSIFICATION_THRESHOLD,
        low_confidence_margin: float = config.LOW_CONFIDENCE_MARGIN,
        use_face_crop: bool = True,
        face_index: int = 0,
        require_face: bool = False,
        include_gradcam: bool = True,
    ) -> PredictionResult:
        """Run full validation, face detection, CNN inference, and Grad-CAM explainability."""
        # Validate image first so bad inputs fail cleanly even if reporting errors
        preprocessed = preprocess_image(image_source, filename=filename)

        # Ensure a real trained model exists (never emit hardcoded/random outputs)
        model = self.load_model()
        input_h = int(model.input_shape[1])
        input_w = int(model.input_shape[2])
        input_c = int(model.input_shape[3])

        # Face detection / cropping (with optional full-image mode)
        face_result = prepare_face_region(
            preprocessed.original_rgb,
            use_face_crop=use_face_crop,
            face_index=face_index,
            require_face=require_face,
        )
        analysis_rgb = (
            face_result.analysis_image
            if face_result.analysis_image is not None
            else preprocessed.original_rgb
        )

        # Preprocess the exact image region selected for inference
        _resized, model_input = preprocess_array(
            analysis_rgb, target_size=(input_w, input_h)
        )

        raw_output = model.predict(model_input, verbose=0)
        fake_prob = float(np.clip(np.asarray(raw_output).reshape(-1)[0], 0.0, 1.0))
        real_prob = float(np.clip(1.0 - fake_prob, 0.0, 1.0))

        predicted_label = "FAKE" if fake_prob >= threshold else "REAL"
        is_low_confidence = abs(fake_prob - threshold) < low_confidence_margin

        warning_parts = []
        if is_low_confidence:
            warning_parts.append(
                f"Inconclusive / low-confidence prediction: P(fake)={fake_prob:.2%} is close "
                f"to the decision threshold ({threshold:.2%}). Interpret with caution."
            )
        if use_face_crop and face_result.used_full_image:
            warning_parts.append(face_result.message)
        warning_message = " ".join(warning_parts) if warning_parts else None

        gradcam_result: Optional[GradCAMResult] = None
        if include_gradcam:
            gradcam_result = generate_gradcam(
                model=model,
                model_input=model_input,
                display_image_rgb=analysis_rgb,
                target_class=predicted_label,
            )

        return PredictionResult(
            timestamp_utc=utc_now_iso(),
            predicted_label=predicted_label,
            fake_probability=fake_prob,
            real_probability=real_prob,
            threshold=float(threshold),
            is_low_confidence=is_low_confidence,
            warning_message=warning_message,
            disclaimer=AUTHENTICITY_DISCLAIMER,
            metadata=preprocessed.metadata,
            face_result=face_result,
            original_image=preprocessed.original_rgb,
            analysis_image=analysis_rgb,
            gradcam=gradcam_result,
            model_path=str(self.model_path),
            model_input_shape=(input_h, input_w, input_c),
        )


def predict_image(
    image_source: ImageInput,
    model_path: Path | str = config.DEFAULT_MODEL_PATH,
    **kwargs: Any,
) -> PredictionResult:
    """Convenience single-call inference wrapper."""
    predictor = DeepGuardPredictor(model_path=model_path)
    return predictor.predict(image_source, **kwargs)
