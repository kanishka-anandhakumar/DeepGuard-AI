# DeepGuard AI — Intelligent Deepfake Image Detection System

![Python](https://img.shields.io/badge/Python-3.11%2B-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras%203-orange)
![Streamlit](https://img.shields.io/badge/Frontend-Streamlit-red)
![Explainability](https://img.shields.io/badge/XAI-Grad--CAM-purple)

---

## 1. Project Abstract

**DeepGuard AI** is an end-to-end deepfake image detection system built with a custom Convolutional Neural Network (CNN) in TensorFlow/Keras, OpenCV for optional face detection and cropping, Grad-CAM for explainable model attention visualizations, and a modern dark-themed Streamlit dashboard. Unlike frontend-only prototypes, DeepGuard AI implements the complete, real machine learning pipeline—from leakage-free dataset splitting and image validation to CNN training, independent test-set evaluation, explainable inference, and downloadable analysis reports.

---

## 2. Problem Statement

Advances in generative adversarial networks (GANs), face-swapping tools, and diffusion models have made manipulated and synthetic facial images increasingly realistic. Manual visual inspection is unreliable at scale. This project provides a reproducible, transparent deep learning workflow to screen uploaded images for manipulation artifacts while explicitly communicating model uncertainty and limitations.

---

## 3. Objectives

- Build a modular, reproducible dataset management pipeline with **70:15:15** splitting and source/identity leakage prevention.
- Validate and preprocess uploaded images (`JPG`, `JPEG`, `PNG`, `WEBP`) with optional OpenCV face cropping and multi-face selection.
- Design and train a **custom CNN from scratch** in TensorFlow/Keras using binary cross-entropy loss, Adam optimizer, callbacks, and class weighting.
- Evaluate models rigorously on an independent test set using Accuracy, Precision, Recall, F1-score, ROC curve, ROC-AUC, confusion matrix, and FP/FN error analysis.
- Integrate **Grad-CAM** to visualize regions influencing CNN predictions.
- Deliver an interactive **Streamlit** dashboard backed strictly by real inference (zero hardcoded or random predictions).

---

## 4. Existing System vs. Proposed System

| Aspect | Existing Basic Prototypes | Proposed System (DeepGuard AI) |
|---|---|---|
| Inference | Often mock/random or notebook-only | Real trained `.keras` CNN backend with explicit missing-model checks |
| Data Splitting | Random image splits prone to identity/frame leakage | Stratified group 70:15:15 split + SHA-256 duplicate overlap audit |
| Face Handling | Silent failure when 0 or multiple faces exist | Optional OpenCV crop, multi-face selector, graceful full-image fallback |
| Explainability | Opaque single label | Grad-CAM heatmaps, overlays, and explicit interpretability caveats |
| Reporting | Console output only | Interactive dashboard + downloadable JSON/TXT reports + session history CSV |

---

## 5. System Architecture

```mermaid
flowchart LR
    A["User Image Upload<br/>(JPG/JPEG/PNG/WEBP)"] --> B["Validation & Decoding<br/>(src/preprocessing.py)"]
    B --> C{"Optional Face Crop<br/>(src/face_detection.py)"}
    C -->|Face selected| D["Resize 128×128 &<br/>Normalize [0,1]"]
    C -->|Full image mode /<br/>No face fallback| D
    D --> E["Trained Custom CNN<br/>(models/deepguard_cnn.keras)"]
    E --> F["Sigmoid P(fake) &<br/>Threshold Logic"]
    E --> G["Grad-CAM Heatmap<br/>(src/gradcam.py)"]
    F --> H["Streamlit Dashboard &<br/>Downloadable Reports"]
    G --> H
```

---

## 6. Custom CNN Architecture

Implemented via Keras Functional API in [`src/model.py`](src/model.py):

| Block / Layer | Configuration | Purpose |
|---|---|---|
| `input_image` | `128 × 128 × 3` | Normalized RGB input |
| `conv2d_block1` + `maxpool_block1` | `Conv2D(32, 3×3, ReLU, same)` + `MaxPooling2D(2×2)` | Low-level edges, color/noise cues |
| `conv2d_block2` + `maxpool_block2` | `Conv2D(64, 3×3, ReLU, same)` + `MaxPooling2D(2×2)` | Textures & blending transitions |
| `conv2d_block3` + `maxpool_block3` | `Conv2D(128, 3×3, ReLU, same)` + `MaxPooling2D(2×2)` | Facial part & artifact patterns |
| `conv2d_block4` | `Conv2D(256, 3×3, ReLU, same)` | High-level semantic features (**Grad-CAM target**) |
| `global_avg_pool` | `GlobalAveragePooling2D` | Spatial aggregation with low overfitting |
| `dense_features` | `Dense(128, ReLU)` | Non-linear classification head |
| `dropout` | `Dropout(0.5)` | Regularization |
| `output_fake_prob` | `Dense(1, Sigmoid)` | Outputs `P(fake)`; `P(real) = 1 − P(fake)` |

**Label Mapping:** `real → 0`, `fake → 1` (explicitly enforced in `config.py` and `src/dataset_loader.py`).

**Compilation:** `BinaryCrossentropy` loss, `Adam` optimizer, metrics: `accuracy`, `precision`, `recall`, `auc`.

---

## 7. Project Structure

```text
Deepfake/
  app.py                          # Streamlit frontend dashboard
  config.py                       # Centralized configuration & hyperparameters
  requirements.txt                # Python 3.11+ dependencies
  README.md
  .gitignore

  models/
    .gitkeep                      # Trained deepguard_cnn.keras saved here

  dataset/
    train/{real,fake}/
    validation/{real,fake}/
    test/{real,fake}/

  src/
    __init__.py
    preprocessing.py              # Validation, resizing, normalization, augmentation
    face_detection.py             # Optional OpenCV Haar cascade cropping & multi-face UI
    model.py                      # Custom CNN definition, loading, metadata
    train.py                      # Training loop, callbacks, checkpointing, resuming
    evaluate.py                   # Independent test-set metrics, plots, error analysis
    predict.py                    # Real CNN inference backend & report exporters
    gradcam.py                    # Grad-CAM heatmap & overlay generator
    dataset_loader.py             # Leakage-free 70:15:15 splitter, tf.data, stats
    utils.py                      # Logging, JSON I/O, exceptions, seeds, GPU setup

  outputs/
    .gitkeep                      # Generated curves, reports, matrices saved here

  tests/
    test_preprocessing.py
    test_model.py
    test_prediction.py

  notebooks/
    deepfake_exploration.ipynb    # Local & Google Colab GPU notebook
```

---

## 8. Dataset Details & Download Instructions

No dataset or pretrained weights are bundled in this repository, and **no fake training metrics are generated**.

### Recommended Public Datasets (Subject to Licensing & Terms)

1. **Kaggle — Real and Fake Face Detection** (e.g., `ciplab/real-and-fake-face-detection` or `xhlulu/140k-real-and-fake-faces`):
   ```bash
   pip install kaggle
   # Configure ~/.kaggle/kaggle.json (or %USERPROFILE%\.kaggle\kaggle.json on Windows)
   kaggle datasets download -d ciplab/real-and-fake-face-detection -p ./raw_dataset --unzip
   ```
2. **FaceForensics++** (requires academic/research access approval from the authors):
   - Request access at https://github.com/ondyari/FaceForensics
   - Extract video frames into per-video subfolders under `raw_dataset/original_sequences/...` (real) and `raw_dataset/manipulated_sequences/...` (fake). `src/dataset_loader.py` automatically groups frames by video/source ID to prevent leakage across train/val/test splits.

---

## 9. Installation

### Windows (PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### macOS / Linux

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

---

## 10. Preparing the Dataset, Training & Evaluation

### Step 1: Validate & Organize Dataset (70:15:15 Leakage-Free Split)

```bash
python -m src.dataset_loader --source ./raw_dataset --organize
```

Optional flag `--remove-corrupted` deletes unreadable files from `--source`. To refresh statistics and plots on an already-split dataset:

```bash
python -m src.dataset_loader --stats
```

### Step 2: Train the CNN

```bash
python -m src.train --epochs 25 --batch-size 32 --lr 0.001
```

To resume training from the last checkpoint:

```bash
python -m src.train --epochs 35 --resume
```

### Step 3: Evaluate on the Independent Test Set

```bash
python -m src.evaluate --model models/deepguard_cnn.keras --threshold 0.50
```

Outputs saved to `outputs/`:
- `training_history.json` & `training_curves.png`
- `evaluation_report.json` & `classification_report.txt`
- `confusion_matrix.png`, `roc_curve.png`, `error_analysis.png`
- `dataset_stats.json`, `dataset_distribution.png`, `dataset_samples.png`
- `split_manifest.json` (includes SHA-256 & source-group leakage audit)

### Google Colab GPU Training

1. Upload this repository to Google Drive (or clone from Git).
2. Open [`notebooks/deepfake_exploration.ipynb`](notebooks/deepfake_exploration.ipynb) in Colab.
3. Select **Runtime → Change runtime type → T4 GPU**.
4. Install dependencies (`!pip install -r requirements.txt`), place your dataset into `raw_dataset/`, and run the cells to split, train, and evaluate.
5. Download the trained `models/deepguard_cnn.keras` and `outputs/` artifacts into your local project to run the Streamlit dashboard locally.

---

## 11. Running the Application & Tests

### Launch Streamlit Dashboard

```bash
streamlit run app.py
```

### Run Automated Tests

```bash
pytest -v
```

---

## 12. Screenshots (Placeholders)

> Add screenshots after training on your dataset and launching `streamlit run app.py`.

- `docs/screenshots/home_dashboard.png` — Home Dashboard & live system status
- `docs/screenshots/image_detection.png` — Prediction result, probability chart & Grad-CAM overlay
- `docs/screenshots/model_performance.png` — Training curves, confusion matrix & ROC curve
- `docs/screenshots/detection_history.png` — Session analysis history & CSV export

---

## 13. Current Results Status

Real, leakage-free evaluation results (`exact_hash_overlap=0`, `source_group_overlap=0`, threshold `0.50`) recorded directly from `outputs/evaluation_report.json`:

| Model | Dataset / Split | Test Samples | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|---|---|---:|---:|---:|---:|---:|---:|
| **`MobileNetV2` (Transfer Learning)** | Combined (`Sowaiba01` + `Hemg`) | 129 | **75.97%** | **75.76%** | **76.92%** | **76.34%** | **0.8089** |
| ↳ *Face-swap subset* | `Sowaiba01/Deepfake` | 66 | **80.3%** | — | — | — | **0.871** |
| ↳ *AI-generated vs. real subset* | `Hemg/AI-Generated-vs-Real` | 63 | **71.4%** | — | — | — | **0.783** |
| **`Custom CNN` (From Scratch)** | `Sowaiba01/Deepfake` only | 69 | **91.30%** | **96.77%** | **85.71%** | **90.91%** | **0.9739** |

> **Honest generalization note:** Both models are trained on modest CPU-scale subsets (`603` train images for `MobileNetV2`, `324` for `Custom CNN`). Unseen modern photorealistic generators (e.g., Flux, Midjourney v6, Imagen/Nano Banana) can produce false negatives. Train on 10,000+ diverse images on GPU for production use.

### Deploy on Streamlit Community Cloud

1. Push this repository to `https://github.com/kanishka-anandhakumar/DeepGuard-AI`.
2. Go to https://share.streamlit.io → **New app**.
3. Select repository `kanishka-anandhakumar/DeepGuard-AI`, branch `main`, main file path `app.py`.
4. Click **Deploy** — trained `.keras` models and evaluation charts are included and load automatically.

---

## 14. Limitations & Ethical Considerations

- **Not a forensic certificate:** Raw sigmoid probabilities are **not** calibrated authenticity confidence scores unless post-hoc calibration (e.g., temperature scaling / Platt scaling) is explicitly measured and validated.
- **Grad-CAM interpretation:** Heatmaps indicate regions influencing CNN activations, not proof of forgery.
- **Domain generalization:** Performance degrades on unseen manipulation techniques (e.g., new diffusion models), heavy compression, social-media resizing, or beauty filters.
- **Bias & fairness:** Training datasets may under-represent certain demographics, lighting conditions, or camera sensors; evaluate across diverse subgroups before real-world deployment.
- **Human-in-the-loop:** Treat automated predictions as a screening signal alongside provenance checks and expert review.

---

## 15. Future Enhancements

- Transfer-learning backbones (e.g., EfficientNet, XceptionNet) alongside the custom CNN baseline.
- Frequency-domain (FFT/DCT) feature fusion for diffusion-generated image artifacts.
- Post-hoc probability calibration (temperature scaling + Expected Calibration Error reporting).
- Stronger face detectors (e.g., MTCNN / RetinaFace / MediaPipe) for profile and occluded faces.
- REST API wrapper (FastAPI) and Docker containerization for production deployment.

---

## 16. References

1. Rössler, A. et al. (2019). *FaceForensics++: Learning to Detect Manipulated Facial Images*. ICCV.
2. Selvaraju, R. R. et al. (2017). *Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization*. ICCV.
3. Chollet, F. et al. *Keras Documentation*. https://keras.io/
4. TensorFlow Developers. *TensorFlow Documentation*. https://www.tensorflow.org/
5. Streamlit Documentation. https://docs.streamlit.io/
"# DeepGuard-AI" 
"# DeepGuard-AI" 
"# DeepGuard-AI" 
