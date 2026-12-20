"""DeepGuard AI — Intelligent Deepfake Image Detection System (Streamlit Dashboard)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

import config
from src.dataset_loader import get_dataset_counts, is_dataset_ready
from src.face_detection import is_opencv_available, prepare_face_region
from src.gradcam import GRADCAM_DISCLAIMER
from src.model import build_cnn_model, get_architecture_details
from src.predict import AUTHENTICITY_DISCLAIMER, DeepGuardPredictor, PredictionResult
from src.preprocessing import load_and_validate_image
from src.utils import (
    DeepGuardError,
    ImageValidationError,
    ModelNotFoundError,
    load_json,
)

# ---------------------------------------------------------------------------
# Page Setup & Theme Styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="DeepGuard AI — Deepfake Image Detection",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    .stApp {
        background: radial-gradient(circle at top right, #172554 0%, #0b1120 45%, #070b14 100%);
        color: #e2e8f0;
    }
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0f172a 0%, #090d1a 100%);
        border-right: 1px solid rgba(99, 102, 241, 0.25);
    }
    .dg-hero {
        background: linear-gradient(135deg, rgba(30, 58, 138, 0.55) 0%, rgba(76, 29, 149, 0.45) 100%);
        border: 1px solid rgba(56, 189, 248, 0.30);
        border-radius: 16px;
        padding: 1.8rem 2rem;
        margin-bottom: 1.4rem;
        box-shadow: 0 12px 32px rgba(0, 0, 0, 0.35);
    }
    .dg-hero h1 {
        color: #f8fafc;
        font-size: 2.1rem;
        font-weight: 700;
        margin-bottom: 0.35rem;
        letter-spacing: -0.02em;
    }
    .dg-hero p {
        color: #cbd5e1;
        font-size: 1.02rem;
        margin: 0;
    }
    .dg-card {
        background: rgba(15, 23, 42, 0.82);
        border: 1px solid rgba(148, 163, 184, 0.20);
        border-radius: 14px;
        padding: 1.05rem 1.15rem;
        margin-bottom: 0.9rem;
        min-height: 116px;
        display: flex;
        flex-direction: column;
        justify-content: space-between;
        box-shadow: 0 8px 20px rgba(0, 0, 0, 0.28);
    }
    .dg-card-title {
        color: #94a3b8;
        font-size: 0.78rem;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        margin-bottom: 0.35rem;
    }
    .dg-card-value {
        color: #f8fafc;
        font-size: clamp(1.05rem, 1.6vw, 1.55rem);
        font-weight: 700;
        line-height: 1.2;
        word-break: normal;
        overflow-wrap: normal;
    }
    .dg-card-sub {
        color: #64748b;
        font-size: 0.82rem;
        margin-top: 0.25rem;
    }
    .dg-badge-real {
        display: inline-block;
        background: linear-gradient(135deg, #0284c7, #0ea5e9);
        color: #f8fafc;
        font-weight: 700;
        font-size: 1.25rem;
        padding: 0.45rem 1.25rem;
        border-radius: 999px;
        letter-spacing: 0.06em;
        border: 1px solid rgba(56, 189, 248, 0.65);
    }
    .dg-badge-fake {
        display: inline-block;
        background: linear-gradient(135deg, #7c3aed, #db2777);
        color: #f8fafc;
        font-weight: 700;
        font-size: 1.25rem;
        padding: 0.45rem 1.25rem;
        border-radius: 999px;
        letter-spacing: 0.06em;
        border: 1px solid rgba(244, 114, 182, 0.65);
    }
    .dg-status-ok {
        color: #38bdf8;
        font-weight: 600;
    }
    .dg-status-warn {
        color: #fbbf24;
        font-weight: 600;
    }
    .dg-step {
        background: rgba(15, 23, 42, 0.72);
        border-left: 3px solid #6366f1;
        border-radius: 10px;
        padding: 0.95rem 1rem;
        min-height: 150px;
        height: 100%;
    }
    .dg-step h4 {
        color: #38bdf8;
        margin: 0 0 0.35rem 0;
        font-size: 0.98rem;
    }
    .dg-step p {
        color: #cbd5e1;
        font-size: 0.88rem;
        margin: 0;
    }
    div.stButton > button[kind="primary"] {
        background: linear-gradient(135deg, #2563eb 0%, #7c3aed 100%);
        border: none;
        color: #ffffff;
        font-weight: 600;
        border-radius: 10px;
        padding: 0.55rem 1.3rem;
    }
    div.stButton > button[kind="primary"]:hover {
        filter: brightness(1.12);
    }
    .dg-disclaimer {
        background: rgba(30, 41, 59, 0.70);
        border: 1px solid rgba(148, 163, 184, 0.25);
        border-left: 4px solid #38bdf8;
        border-radius: 10px;
        padding: 0.85rem 1rem;
        color: #cbd5e1;
        font-size: 0.88rem;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Session & Cached Resources
# ---------------------------------------------------------------------------
def _init_session_state() -> None:
    if "detection_history" not in st.session_state:
        st.session_state["detection_history"] = []
    if "last_prediction" not in st.session_state:
        st.session_state["last_prediction"] = None
    if "last_upload_key" not in st.session_state:
        st.session_state["last_upload_key"] = None


@st.cache_resource
def get_predictor(model_path: str) -> DeepGuardPredictor:
    return DeepGuardPredictor(model_path=model_path)


@st.cache_data(show_spinner=False)
def get_default_architecture_info() -> Dict[str, Any]:
    model = build_cnn_model(compile_model_flag=False)
    return get_architecture_details(model)


def _metric_card(title: str, value: str, subtitle: str = "") -> None:
    st.markdown(
        f"""
        <div class="dg-card">
            <div class="dg-card-title">{title}</div>
            <div class="dg-card-value">{value}</div>
            <div class="dg-card-sub">{subtitle}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _plot_probability_bars(real_prob: float, fake_prob: float, threshold: float):
    """Create a sleek dark-theme horizontal probability bar chart."""
    fig, ax = plt.subplots(figsize=(6.4, 2.4), facecolor="#0f172a")
    ax.set_facecolor("#0f172a")

    labels = ["FAKE", "REAL"]
    values = [fake_prob * 100.0, real_prob * 100.0]
    colors = ["#8b5cf6", "#38bdf8"]

    bars = ax.barh(labels, values, color=colors, height=0.52, edgecolor="none")
    ax.axvline(threshold * 100.0, color="#fbbf24", linestyle="--", linewidth=1.6, label=f"Threshold ({threshold:.0%})")
    ax.set_xlim(0, 108)
    ax.set_xlabel("Raw CNN Sigmoid Probability (%)", color="#94a3b8", fontsize=9.5)
    ax.tick_params(axis="y", colors="#f8fafc", labelsize=10.5)
    ax.tick_params(axis="x", colors="#94a3b8", labelsize=9)
    ax.grid(axis="x", linestyle="--", alpha=0.2, color="#64748b")

    for bar, val in zip(bars, values):
        ax.text(
            min(val + 1.8, 96.0),
            bar.get_y() + bar.get_height() / 2,
            f"{val:.2f}%",
            va="center",
            ha="left" if val < 90 else "right",
            color="#f8fafc",
            fontweight="bold",
            fontsize=10,
        )

    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("bottom", "left"):
        ax.spines[spine].set_color("#334155")
    ax.legend(loc="lower right", facecolor="#1e293b", edgecolor="#334155", labelcolor="#f8fafc", fontsize=8.5)

    plt.tight_layout()
    return fig


def _record_history(result: PredictionResult) -> None:
    entry = {
        "filename": result.metadata.filename,
        "prediction": result.predicted_label,
        "fake_prob_pct": round(result.fake_probability * 100.0, 2),
        "real_prob_pct": round(result.real_probability * 100.0, 2),
        "threshold": result.threshold,
        "mode": "Full Image" if result.face_result.used_full_image else f"Face #{(result.face_result.selected_face_index or 0) + 1}",
        "low_confidence": "Yes" if result.is_low_confidence else "No",
        "timestamp_utc": result.timestamp_utc,
    }
    st.session_state["detection_history"].insert(0, entry)


# ---------------------------------------------------------------------------
# Sidebar Navigation & Live System Status
# ---------------------------------------------------------------------------
def _discover_available_models() -> Dict[str, str]:
    """Return friendly label -> model path mapping for trained models on disk."""
    options: Dict[str, str] = {}
    mobilenet_path = config.MODELS_DIR / "deepguard_mobilenetv2.keras"
    cnn_path = config.DEFAULT_MODEL_PATH
    if mobilenet_path.is_file():
        options["MobileNetV2 — AI-Gen + Face-Swap (Recommended)"] = str(mobilenet_path)
    if cnn_path.is_file():
        options["Custom CNN — Face-Swap Baseline"] = str(cnn_path)
    if not options:
        options["Custom CNN (Not Trained)"] = str(cnn_path)
    return options


def _render_sidebar() -> tuple[str, DeepGuardPredictor]:
    st.sidebar.markdown(
        """
        <div style="padding: 0.4rem 0 0.8rem 0;">
            <div style="font-size: 1.35rem; font-weight: 800; color: #f8fafc;">🛡️ DeepGuard AI</div>
            <div style="font-size: 0.8rem; color: #94a3b8;">AI-Generated &amp; Deepfake Detection</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    page = st.sidebar.radio(
        "Navigation",
        [
            "Home Dashboard",
            "Image Detection",
            "Model Performance",
            "Detection History",
            "About",
        ],
        index=0,
    )
    st.sidebar.markdown("---")

    model_options = _discover_available_models()
    selected_label = st.sidebar.selectbox(
        "Active Model",
        options=list(model_options.keys()),
        index=0,
        help="MobileNetV2 was trained on both AI-generated images and InsightFace face-swaps; the custom CNN is the face-swap baseline.",
    )
    selected_path = model_options[selected_label]
    predictor = get_predictor(selected_path)
    st.sidebar.markdown("---")

    status = predictor.get_model_status()
    ds_ready, _ds_msg = is_dataset_ready()
    st.sidebar.markdown("**System Status**")
    if status["available"]:
        st.sidebar.markdown('<span class="dg-status-ok">● Trained Model Ready</span>', unsafe_allow_html=True)
    else:
        st.sidebar.markdown('<span class="dg-status-warn">● Model Not Trained</span>', unsafe_allow_html=True)
    if ds_ready:
        st.sidebar.markdown('<span class="dg-status-ok">● Dataset Splits Ready</span>', unsafe_allow_html=True)
    else:
        st.sidebar.markdown('<span class="dg-status-warn">● Dataset Not Prepared</span>', unsafe_allow_html=True)
    if is_opencv_available():
        st.sidebar.markdown('<span class="dg-status-ok">● OpenCV Face Detection Ready</span>', unsafe_allow_html=True)
    else:
        st.sidebar.markdown('<span class="dg-status-warn">● OpenCV Not Installed</span>', unsafe_allow_html=True)

    st.sidebar.markdown("---")
    st.sidebar.caption(
        f"Model path: `{Path(selected_path).name}`\n\n"
        f"Input resolution: `{config.IMAGE_WIDTH}×{config.IMAGE_HEIGHT}×{config.IMAGE_CHANNELS}`\n\n"
        f"Session analyses: `{len(st.session_state['detection_history'])}`"
    )
    return page, predictor


# ---------------------------------------------------------------------------
# Pages
# ---------------------------------------------------------------------------
def page_home(predictor: DeepGuardPredictor) -> None:
    st.markdown(
        """
        <div class="dg-hero">
            <h1>DeepGuard AI — Intelligent Deepfake Image Detection</h1>
            <p>End-to-end Convolutional Neural Network pipeline with leakage-free dataset splitting,
            optional OpenCV face localization, real Keras inference, and Grad-CAM visual explainability.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    model_status = predictor.get_model_status()
    ds_ready, ds_msg = is_dataset_ready()
    ds_counts = get_dataset_counts()
    total_ds_images = sum(v["total"] for v in ds_counts.values())
    eval_report = load_json(config.EVALUATION_REPORT_PATH)
    session_count = len(st.session_state["detection_history"])

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        _metric_card("Session Analyses", str(session_count), "Images analyzed this session")
    with c2:
        _metric_card(
            "Model Status",
            "READY" if model_status["available"] else "MISSING",
            Path(model_status["model_path"]).name if model_status["available"] else "Training required",
        )
    with c3:
        _metric_card(
            "Dataset Images",
            str(total_ds_images),
            "Splits ready" if ds_ready else "Awaiting dataset",
        )
    with c4:
        if eval_report and "metrics" in eval_report:
            acc_val = eval_report["metrics"].get("accuracy")
            _metric_card(
                "Test Accuracy",
                f"{acc_val * 100:.1f}%" if acc_val is not None else "N/A",
                f"n={eval_report.get('test_samples', 0)} test images",
            )
        else:
            _metric_card("Test Accuracy", "Not Evaluated", "Run src.evaluate after training")

    if not model_status["available"]:
        st.warning(
            "**No trained model found.** DeepGuard AI never generates hardcoded or random predictions. "
            "To enable real CNN inference, prepare a real/fake dataset and train the model:\n\n"
            "```bash\n"
            "python -m src.dataset_loader --source ./raw_dataset --organize\n"
            "python -m src.train --epochs 25 --batch-size 32\n"
            "python -m src.evaluate\n"
            "```"
        )
    elif not ds_ready:
        st.info(ds_msg)

    st.markdown("### How the Detection System Works")
    s1, s2, s3, s4 = st.columns(4)
    with s1:
        st.markdown(
            """<div class="dg-step"><h4>1. Validate &amp; Preprocess</h4>
            <p>Verifies JPG, JPEG, PNG, or WEBP integrity, file size, dimensions, EXIF orientation,
            and converts cleanly to RGB.</p></div>""",
            unsafe_allow_html=True,
        )
    with s2:
        st.markdown(
            """<div class="dg-step"><h4>2. Optional Face Crop</h4>
            <p>Detects one or multiple faces via OpenCV Haar Cascades with a context margin,
            or preserves the full image when requested.</p></div>""",
            unsafe_allow_html=True,
        )
    with s3:
        st.markdown(
            """<div class="dg-step"><h4>3. Custom CNN Inference</h4>
            <p>Resizes to 128×128×3, normalizes pixels to [0, 1], and runs the trained 4-block
            Keras CNN outputting P(fake).</p></div>""",
            unsafe_allow_html=True,
        )
    with s4:
        st.markdown(
            """<div class="dg-step"><h4>4. Grad-CAM &amp; Report</h4>
            <p>Computes last-layer Grad-CAM attention heatmaps, applies threshold logic with
            uncertainty warnings, and exports reports.</p></div>""",
            unsafe_allow_html=True,
        )

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown(
        f'<div class="dg-disclaimer"><strong>Important Notice:</strong> {AUTHENTICITY_DISCLAIMER}</div>',
        unsafe_allow_html=True,
    )


def page_detection(predictor: DeepGuardPredictor) -> None:
    st.markdown("## 🔍 Image Detection")
    active_name = Path(predictor.model_path).name
    is_dual = "mobilenet" in active_name.lower()
    if is_dual:
        st.caption(
            f"Active model: `{active_name}` — trained on **862 combined images** "
            "(AI-generated vs. real + InsightFace face-swaps). "
            "Upload a JPG, JPEG, PNG, or WEBP image for prediction & Grad-CAM."
        )
    else:
        st.caption(
            f"Active model: `{active_name}` — trained on **face-swap baseline**. "
            "Switch to **MobileNetV2** in the sidebar for general AI-generated vs. realistic images."
        )

    model_status = predictor.get_model_status()
    if not model_status["available"]:
        st.error(
            f"Trained model not found at `{config.DEFAULT_MODEL_PATH}`.\n\n"
            "Real inference is disabled until a model is trained. "
            "No placeholder or random predictions will be generated.\n\n"
            "Next steps:\n"
            "1. Organize a real/fake facial dataset: `python -m src.dataset_loader --source ./raw_dataset --organize`\n"
            "2. Train the CNN: `python -m src.train --epochs 25 --batch-size 32`\n"
            "3. Evaluate on test set: `python -m src.evaluate`"
        )

    col_left, col_right = st.columns([1.05, 1.0])
    with col_left:
        uploaded = st.file_uploader(
            "Drag and drop or browse an image",
            type=["jpg", "jpeg", "png", "webp"],
            help=f"Maximum file size: {config.MAX_FILE_SIZE_MB:.1f} MB. Min resolution: {config.MIN_IMAGE_DIMENSION}×{config.MIN_IMAGE_DIMENSION}px.",
        )

    with col_right:
        st.markdown("**Analysis Options**")
        opt_c1, opt_c2 = st.columns(2)
        with opt_c1:
            use_face_crop = st.checkbox(
                "Crop detected face (OpenCV)",
                value=False,
                help="Keep unchecked for full-scene AI-generated images or already-cropped portraits. Enable only for wide photos containing a small face.",
            )
            require_face = st.checkbox(
                "Require a face to proceed",
                value=False,
                disabled=not use_face_crop,
                help="If disabled, images without detected faces gracefully fall back to full-image analysis.",
            )
        with opt_c2:
            include_gradcam = st.checkbox("Generate Grad-CAM heatmap", value=True)
            threshold = st.slider(
                "FAKE decision threshold",
                min_value=0.10,
                max_value=0.90,
                value=float(config.CLASSIFICATION_THRESHOLD),
                step=0.05,
                help="Predicted FAKE if P(fake) >= threshold; otherwise REAL.",
            )

    if uploaded is None:
        st.info("Upload an image above to begin analysis.")
        return

    file_bytes = uploaded.getvalue()
    upload_key = f"{uploaded.name}:{len(file_bytes)}"
    if st.session_state["last_upload_key"] != upload_key:
        st.session_state["last_upload_key"] = upload_key
        st.session_state["last_prediction"] = None

    try:
        preview_rgb, preview_meta = load_and_validate_image(file_bytes, filename=uploaded.name)
    except ImageValidationError as exc:
        st.error(f"Invalid image upload: {exc}")
        return

    # Optional face selection when multiple faces exist
    selected_face_index = 0
    if use_face_crop and is_opencv_available():
        preview_faces = prepare_face_region(
            preview_rgb, use_face_crop=True, face_index=0, require_face=False
        )
        if preview_faces.face_count > 1:
            labels = [
                f"Face {i + 1} ({f.width}×{f.height}px)"
                for i, f in enumerate(preview_faces.faces)
            ]
            choice = st.selectbox(
                f"{preview_faces.face_count} faces detected — select which face to analyze:",
                options=list(range(len(labels))),
                format_func=lambda i: labels[i],
                index=0,
            )
            selected_face_index = int(choice)
        elif preview_faces.face_count == 0:
            st.info(preview_faces.message)
    elif use_face_crop and not is_opencv_available():
        st.info(
            "OpenCV (`cv2`) is not currently installed. Analysis will run on the full image. "
            "Install `opencv-python-headless` to enable face cropping."
        )

    prev_c1, prev_c2 = st.columns([1.0, 1.2])
    with prev_c1:
        st.image(preview_rgb, caption=f"Preview: {preview_meta.filename} ({preview_meta.original_width}×{preview_meta.original_height}, {preview_meta.image_format})", use_container_width=True)
    with prev_c2:
        st.markdown('<div class="dg-card">', unsafe_allow_html=True)
        st.markdown(f"**File:** `{preview_meta.filename}`")
        st.markdown(f"**Format:** `{preview_meta.image_format}` | **Mode:** `{preview_meta.original_mode}`")
        st.markdown(f"**Resolution:** `{preview_meta.original_width} × {preview_meta.original_height}` px")
        st.markdown(f"**Size:** `{preview_meta.to_dict()['file_size_human']}`")
        st.markdown(f"**Analysis mode:** `{'Cropped Face' if use_face_crop else 'Full Image'}`")
        st.markdown("</div>", unsafe_allow_html=True)
        analyze_clicked = st.button("Analyze Image", type="primary", use_container_width=True)

    if analyze_clicked:
        with st.spinner("Running CNN preprocessing, inference, and Grad-CAM..."):
            try:
                result = predictor.predict(
                    image_source=file_bytes,
                    filename=uploaded.name,
                    threshold=threshold,
                    use_face_crop=use_face_crop,
                    face_index=selected_face_index,
                    require_face=require_face,
                    include_gradcam=include_gradcam,
                )
                st.session_state["last_prediction"] = result
                _record_history(result)
            except ModelNotFoundError as exc:
                st.error(str(exc))
                return
            except DeepGuardError as exc:
                st.error(f"Analysis failed: {exc}")
                return
            except Exception as exc:
                st.error(f"Unexpected inference error: {exc}")
                return

    result: PredictionResult | None = st.session_state.get("last_prediction")
    if result is None:
        return

    st.markdown("---")
    st.markdown("### Prediction Result")

    badge_html = (
        f'<span class="dg-badge-fake">PREDICTION: {result.predicted_label}</span>'
        if result.predicted_label == "FAKE"
        else f'<span class="dg-badge-real">PREDICTION: {result.predicted_label}</span>'
    )
    res_c1, res_c2, res_c3 = st.columns([1.2, 1.0, 1.0])
    with res_c1:
        st.markdown(badge_html, unsafe_allow_html=True)
        st.caption(
            f"Decision rule: FAKE if P(fake) ≥ {result.threshold:.2f}, else REAL."
        )
    with res_c2:
        _metric_card("Real Probability", f"{result.real_probability * 100:.2f}%", "Raw CNN score (1 − P(fake))")
    with res_c3:
        _metric_card("Fake Probability", f"{result.fake_probability * 100:.2f}%", "Raw CNN sigmoid output")

    if result.warning_message:
        st.warning(result.warning_message)

    fig = _plot_probability_bars(result.real_probability, result.fake_probability, result.threshold)
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

    st.markdown(
        f'<div class="dg-disclaimer"><strong>Interpretation Note:</strong> {result.disclaimer}</div>',
        unsafe_allow_html=True,
    )

    st.markdown("### Explainable AI — Grad-CAM Visualization")
    if result.gradcam is not None:
        v1, v2, v3, v4 = st.columns(4)
        with v1:
            caption = (
                "Original + Face Boxes"
                if result.face_result.face_count > 0
                else "Original Image"
            )
            st.image(
                result.face_result.annotated_image
                if result.face_result.annotated_image is not None
                else result.original_image,
                caption=caption,
                use_container_width=True,
            )
        with v2:
            st.image(
                result.analysis_image,
                caption="Analyzed Region (CNN Input)",
                use_container_width=True,
            )
        with v3:
            st.image(
                result.gradcam.heatmap_colored,
                caption=f"Grad-CAM Heatmap ({result.gradcam.target_layer_name})",
                use_container_width=True,
            )
        with v4:
            st.image(
                result.gradcam.overlay_image,
                caption=f"Overlay (explaining {result.gradcam.explained_class})",
                use_container_width=True,
            )
        st.info(GRADCAM_DISCLAIMER)
    else:
        st.caption("Grad-CAM generation was disabled for this run.")

    st.markdown("### Download Prediction Report")
    dl1, dl2 = st.columns(2)
    base_name = Path(result.metadata.filename).stem
    with dl1:
        st.download_button(
            "Download JSON Report",
            data=result.to_report_json(),
            file_name=f"deepguard_report_{base_name}.json",
            mime="application/json",
            use_container_width=True,
        )
    with dl2:
        st.download_button(
            "Download Text Report",
            data=result.to_report_text(),
            file_name=f"deepguard_report_{base_name}.txt",
            mime="text/plain",
            use_container_width=True,
        )


def page_performance() -> None:
    st.markdown("## 📊 Model Performance & Dataset Analytics")

    eval_report = load_json(config.EVALUATION_REPORT_PATH)
    history = load_json(config.TRAINING_HISTORY_PATH)
    ds_stats = load_json(config.DATASET_STATS_PATH)
    model_meta = load_json(config.MODEL_METADATA_PATH)

    if eval_report and "metrics" in eval_report:
        m = eval_report["metrics"]
        c1, c2, c3, c4, c5 = st.columns(5)
        with c1:
            _metric_card("Accuracy", f"{m['accuracy'] * 100:.2f}%", f"n={eval_report['test_samples']}")
        with c2:
            _metric_card("Precision", f"{m['precision'] * 100:.2f}%", "Fake class")
        with c3:
            _metric_card("Recall", f"{m['recall'] * 100:.2f}%", "Fake class")
        with c4:
            _metric_card("F1-Score", f"{m['f1_score'] * 100:.2f}%", "Harmonic mean")
        with c5:
            auc_val = m.get("roc_auc")
            _metric_card("ROC-AUC", f"{auc_val:.4f}" if auc_val is not None else "N/A", "Test set")
    else:
        st.warning(
            "No real evaluation report found yet (`outputs/evaluation_report.json`). "
            "Train and evaluate the model to populate authentic metrics:\n\n"
            "```bash\n"
            "python -m src.train --epochs 25 --batch-size 32\n"
            "python -m src.evaluate\n"
            "```"
        )

    st.markdown("### Training History Curves")
    if config.TRAINING_CURVES_PATH.is_file():
        st.image(str(config.TRAINING_CURVES_PATH), use_container_width=True)
    elif history:
        st.line_chart(pd.DataFrame(history))
    else:
        st.info("No training history saved yet (`outputs/training_curves.png`).")

    st.markdown("### Test-Set Diagnostics")
    diag_c1, diag_c2 = st.columns(2)
    with diag_c1:
        if config.CONFUSION_MATRIX_PATH.is_file():
            st.image(str(config.CONFUSION_MATRIX_PATH), caption="Confusion Matrix", use_container_width=True)
        else:
            st.info("Confusion matrix plot will appear after running `python -m src.evaluate`.")
    with diag_c2:
        if config.ROC_CURVE_PATH.is_file():
            st.image(str(config.ROC_CURVE_PATH), caption="ROC Curve", use_container_width=True)
        else:
            st.info("ROC curve plot will appear after running `python -m src.evaluate`.")

    if eval_report:
        with st.expander("Class-wise Metrics & Error Explanations", expanded=True):
            cw = eval_report.get("class_wise_metrics", {})
            rows = []
            for cls_name in ("real", "fake"):
                entry = cw.get(cls_name, {})
                rows.append(
                    {
                        "Class": cls_name.upper(),
                        "Precision": round(float(entry.get("precision", 0.0)), 4),
                        "Recall": round(float(entry.get("recall", 0.0)), 4),
                        "F1-Score": round(float(entry.get("f1-score", 0.0)), 4),
                        "Support": int(entry.get("support", 0)),
                    }
                )
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
            err = eval_report.get("error_explanations", {})
            if err.get("false_positives"):
                st.markdown(f"**False Positives:** {err['false_positives']}")
            if err.get("false_negatives"):
                st.markdown(f"**False Negatives:** {err['false_negatives']}")

    if config.ERROR_ANALYSIS_PATH.is_file():
        st.markdown("### Misclassification Sample Review")
        st.image(str(config.ERROR_ANALYSIS_PATH), use_container_width=True)

    st.markdown("### Dataset Distribution")
    counts = get_dataset_counts()
    ds_rows = [
        {"Split": s.capitalize(), "Real": v["real"], "Fake": v["fake"], "Total": v["total"]}
        for s, v in counts.items()
    ]
    ds_col1, ds_col2 = st.columns([1.25, 1.15])
    with ds_col1:
        st.dataframe(pd.DataFrame(ds_rows), use_container_width=True, hide_index=True)
        if ds_stats and ds_stats.get("train_class_weights"):
            st.caption(f"Balanced class weights: `{ds_stats['train_class_weights']}`")
    with ds_col2:
        if config.DATASET_DISTRIBUTION_PATH.is_file():
            st.image(str(config.DATASET_DISTRIBUTION_PATH), use_container_width=True)
        else:
            st.info("Dataset distribution plot will appear after organizing or summarizing dataset.")

    st.markdown("### CNN Architecture Specification")
    arch = model_meta.get("architecture") if model_meta else get_default_architecture_info()
    st.caption(
        f"Model: `{arch['model_name']}` | Input: `{tuple(arch['input_shape'])}` | "
        f"Total Params: `{arch['total_params']:,}` | Grad-CAM Layer: `{arch['last_conv_layer']}`"
    )
    st.dataframe(pd.DataFrame(arch["layers"]), use_container_width=True, hide_index=True)


def page_history() -> None:
    st.markdown("## 🕒 Detection History (Current Session)")
    history: List[Dict[str, Any]] = st.session_state["detection_history"]

    if not history:
        st.info("No images analyzed in this session yet. Go to **Image Detection** to run an analysis.")
        return

    df = pd.DataFrame(history)
    df_display = df.rename(
        columns={
            "filename": "Filename",
            "prediction": "Prediction",
            "fake_prob_pct": "Fake Prob (%)",
            "real_prob_pct": "Real Prob (%)",
            "threshold": "Threshold",
            "mode": "Mode",
            "low_confidence": "Low Confidence",
            "timestamp_utc": "Timestamp (UTC)",
        }
    )
    st.dataframe(df_display, use_container_width=True, hide_index=True)

    c1, c2 = st.columns([1.0, 1.0])
    with c1:
        st.download_button(
            "Export Session History (CSV)",
            data=df_display.to_csv(index=False),
            file_name="deepguard_session_history.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with c2:
        if st.button("Clear Session History", type="secondary", use_container_width=True):
            st.session_state["detection_history"] = []
            st.session_state["last_prediction"] = None
            st.rerun()


def page_about() -> None:
    st.markdown("## ℹ️ About DeepGuard AI")
    st.markdown(
        """
        **DeepGuard AI** is an end-to-end deepfake image detection system built with a custom
        Convolutional Neural Network (CNN) in TensorFlow/Keras, OpenCV for optional face localization,
        Grad-CAM for explainable model attention, and a Streamlit security dashboard.

        ### Custom CNN Architecture
        - **Input:** `128 × 128 × 3` RGB normalized to `[0, 1]`
        - **Block 1:** `Conv2D(32, 3×3, ReLU, same)` → `MaxPooling2D(2×2)`
        - **Block 2:** `Conv2D(64, 3×3, ReLU, same)` → `MaxPooling2D(2×2)`
        - **Block 3:** `Conv2D(128, 3×3, ReLU, same)` → `MaxPooling2D(2×2)`
        - **Block 4:** `Conv2D(256, 3×3, ReLU, same)` *(Grad-CAM target layer)*
        - **Head:** `GlobalAveragePooling2D` → `Dense(128, ReLU)` → `Dropout(0.5)` → `Dense(1, Sigmoid)`

        ### Supported Datasets (Licensing & Access Apply)
        - **Kaggle Real and Fake Face Detection** datasets (requires a Kaggle account/API token).
        - **FaceForensics++** extracted frames (requires academic/research access agreement).
        - Reproducible **70:15:15** split with source/identity grouping and SHA-256 leakage checks.

        ### Technology Stack
        `Python 3.11+` · `TensorFlow / Keras` · `OpenCV` · `NumPy` · `Pandas` · `Scikit-learn` ·
        `Matplotlib` · `Seaborn` · `Grad-CAM` · `Pillow` · `Streamlit` · `pytest`

        ### Limitations & Ethical Considerations
        - **No authenticity guarantee:** Raw sigmoid outputs are **not** calibrated authenticity
          confidence scores and do not constitute a forensic authenticity certificate.
        - **Domain shift:** Accuracy depends heavily on training data diversity. Modern diffusion
          generators, heavy compression, beauty filters, or unseen ethnicities/lighting can trigger
          false positives or false negatives.
        - **Grad-CAM caveat:** Heatmaps reflect regions influencing the CNN score, not definitive
          proof of editing or manipulation.
        - **Responsible use:** Always pair automated screening with human review and provenance
          verification before taking high-stakes decisions.
        """
    )


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------
def main() -> None:
    _init_session_state()
    page, predictor = _render_sidebar()

    if page == "Home Dashboard":
        page_home(predictor)
    elif page == "Image Detection":
        page_detection(predictor)
    elif page == "Model Performance":
        page_performance()
    elif page == "Detection History":
        page_history()
    elif page == "About":
        page_about()


if __name__ == "__main__":
    main()
