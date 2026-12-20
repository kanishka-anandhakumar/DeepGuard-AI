"""Independent test-set evaluation module with metrics, plots, and error analysis."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    auc,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_curve,
)

import config
from src.dataset_loader import create_tf_datasets
from src.model import load_trained_model
from src.utils import get_logger, save_json, utc_now_iso

try:
    import seaborn as sns

    _SNS_AVAILABLE = True
except ImportError:  # pragma: no cover
    sns = None  # type: ignore[assignment]
    _SNS_AVAILABLE = False

logger = get_logger("deepguard.evaluate")


def plot_confusion_matrix(
    cm: np.ndarray, output_path: Optional[Path] = None
) -> Path:
    """Save a dark-themed confusion matrix heatmap."""
    target_path = Path(output_path) if output_path is not None else config.CONFUSION_MATRIX_PATH
    fig, ax = plt.subplots(figsize=(6.2, 5.4), facecolor="#0b1120")
    ax.set_facecolor("#111827")
    labels = ["Real (0)", "Fake (1)"]

    if _SNS_AVAILABLE and sns is not None:
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=labels,
            yticklabels=labels,
            cbar=True,
            linewidths=1.5,
            linecolor="#0b1120",
            annot_kws={"size": 14, "weight": "bold"},
            ax=ax,
        )
    else:
        im = ax.imshow(cm, cmap="Blues")
        fig.colorbar(im, ax=ax)
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(labels)
        ax.set_yticklabels(labels)
        thresh = cm.max() / 2.0 if cm.size else 0
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(
                    j,
                    i,
                    f"{int(cm[i, j])}",
                    ha="center",
                    va="center",
                    color="#0b1120" if cm[i, j] > thresh else "#f8fafc",
                    fontsize=14,
                    fontweight="bold",
                )

    ax.set_xlabel("Predicted Label", color="#cbd5e1", fontsize=11, labelpad=8)
    ax.set_ylabel("True Label", color="#cbd5e1", fontsize=11, labelpad=8)
    ax.set_title("DeepGuard AI — Test Confusion Matrix", color="#f8fafc", fontsize=13, pad=12)
    ax.tick_params(colors="#e2e8f0")

    target_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(target_path, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)
    return target_path


def plot_roc_curve(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    output_path: Optional[Path] = None,
) -> Optional[float]:
    """Compute ROC-AUC and save ROC curve plot (returns None if only 1 class present)."""
    target_path = Path(output_path) if output_path is not None else config.ROC_CURVE_PATH
    if len(np.unique(y_true)) < 2:
        logger.warning("ROC curve requires both real and fake classes in test set.")
        return None

    fpr, tpr, _thresholds = roc_curve(y_true, y_prob)
    roc_auc = float(auc(fpr, tpr))

    fig, ax = plt.subplots(figsize=(6.8, 5.4), facecolor="#0b1120")
    ax.set_facecolor("#111827")
    ax.plot(fpr, tpr, color="#38bdf8", linewidth=2.4, label=f"CNN ROC (AUC = {roc_auc:.4f})")
    ax.plot([0, 1], [0, 1], color="#64748b", linestyle="--", linewidth=1.4, label="Random Baseline")
    ax.fill_between(fpr, tpr, alpha=0.15, color="#8b5cf6")

    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.02])
    ax.set_xlabel("False Positive Rate (Real flagged as Fake)", color="#cbd5e1", fontsize=10.5)
    ax.set_ylabel("True Positive Rate (Fake detected)", color="#cbd5e1", fontsize=10.5)
    ax.set_title("DeepGuard AI — ROC Curve", color="#f8fafc", fontsize=13, pad=12)
    ax.grid(True, linestyle="--", alpha=0.25, color="#64748b")
    ax.tick_params(colors="#94a3b8")
    ax.legend(loc="lower right", facecolor="#1e293b", edgecolor="#334155", labelcolor="#f8fafc")
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("bottom", "left"):
        ax.spines[spine].set_color("#334155")

    target_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(target_path, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)
    return roc_auc


def plot_error_analysis(
    paths: List[str],
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    output_path: Optional[Path] = None,
    max_samples: int = 8,
) -> Optional[Path]:
    """Save a grid highlighting sample false positives and false negatives."""
    target_path = Path(output_path) if output_path is not None else config.ERROR_ANALYSIS_PATH
    fp_indices = np.where((y_true == 0) & (y_pred == 1))[0][: max_samples // 2]
    fn_indices = np.where((y_true == 1) & (y_pred == 0))[0][: max_samples // 2]
    chosen = [(idx, "FP (Real -> Fake)", "#f59e0b") for idx in fp_indices] + [
        (idx, "FN (Fake -> Real)", "#ef4444") for idx in fn_indices
    ]
    if not chosen:
        return None

    cols = min(4, len(chosen))
    rows = int(np.ceil(len(chosen) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3.1, rows * 3.3), facecolor="#0b1120")
    axes_flat = np.array(axes).reshape(-1)

    for ax in axes_flat:
        ax.set_facecolor("#0b1120")
        ax.axis("off")

    for ax, (idx, tag, color) in zip(axes_flat, chosen):
        try:
            with Image.open(paths[idx]) as im:
                ax.imshow(im.convert("RGB"))
            ax.set_title(
                f"{tag}\nP(fake)={y_prob[idx]:.2f}",
                color=color,
                fontsize=9.5,
                fontweight="bold",
            )
        except Exception:
            ax.text(0.5, 0.5, "Image error", color="#ef4444", ha="center")

    fig.suptitle("Error Analysis — Sample Misclassifications", color="#f8fafc", fontsize=13)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(target_path, dpi=140, facecolor=fig.get_facecolor())
    plt.close(fig)
    return target_path


def evaluate_model(
    model_path: Path | str = config.DEFAULT_MODEL_PATH,
    dataset_dir: Path | str = config.DATASET_DIR,
    batch_size: int = config.DEFAULT_BATCH_SIZE,
    threshold: float = config.CLASSIFICATION_THRESHOLD,
    image_size: Optional[int] = None,
) -> Dict[str, Any]:
    """Evaluate a trained CNN model on the independent test set and save artifacts."""
    model = load_trained_model(model_path)
    inferred_size = image_size or int(model.input_shape[1])
    _train_ds, _val_ds, test_ds, meta = create_tf_datasets(
        dataset_dir=dataset_dir,
        image_size=(inferred_size, inferred_size),
        batch_size=batch_size,
        augment_train=False,
    )

    y_true = np.array(meta["test_labels"], dtype=int)
    y_prob = model.predict(test_ds, verbose=0).reshape(-1)
    y_prob = np.clip(y_prob, 0.0, 1.0)
    y_pred = (y_prob >= threshold).astype(int)

    acc = float(accuracy_score(y_true, y_pred))
    precision = float(precision_score(y_true, y_pred, zero_division=0))
    recall = float(recall_score(y_true, y_pred, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(v) for v in cm.ravel())

    plot_confusion_matrix(cm, config.CONFUSION_MATRIX_PATH)
    roc_auc = plot_roc_curve(y_true, y_prob, config.ROC_CURVE_PATH)
    error_plot_path = plot_error_analysis(
        meta["test_paths"], y_true, y_pred, y_prob, config.ERROR_ANALYSIS_PATH
    )

    cls_report_dict = classification_report(
        y_true,
        y_pred,
        labels=[0, 1],
        target_names=["real", "fake"],
        output_dict=True,
        zero_division=0,
    )
    cls_report_text = classification_report(
        y_true,
        y_pred,
        labels=[0, 1],
        target_names=["real", "fake"],
        zero_division=0,
    )
    config.CLASSIFICATION_REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    config.CLASSIFICATION_REPORT_PATH.write_text(cls_report_text, encoding="utf-8")

    total_real = tn + fp
    total_fake = fn + tp
    fpr = float(fp / total_real) if total_real else 0.0
    fnr = float(fn / total_fake) if total_fake else 0.0

    report = {
        "evaluated_at_utc": utc_now_iso(),
        "model_path": str(model_path),
        "dataset_dir": str(dataset_dir),
        "test_samples": int(len(y_true)),
        "threshold": float(threshold),
        "metrics": {
            "accuracy": round(acc, 5),
            "precision": round(precision, 5),
            "recall": round(recall, 5),
            "f1_score": round(f1, 5),
            "roc_auc": round(roc_auc, 5) if roc_auc is not None else None,
        },
        "confusion_matrix": {
            "matrix": cm.tolist(),
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "tp": tp,
            "false_positive_rate": round(fpr, 5),
            "false_negative_rate": round(fnr, 5),
        },
        "error_explanations": {
            "false_positives": (
                f"{fp} authentic (REAL) image(s) were misclassified as FAKE "
                f"(FPR={fpr:.2%}). Common causes include heavy JPEG compression, "
                "aggressive smoothing/beauty filters, harsh lighting, or out-of-distribution faces."
            ),
            "false_negatives": (
                f"{fn} manipulated (FAKE) image(s) were misclassified as REAL "
                f"(FNR={fnr:.2%}). High-quality GAN/diffusion edits, low resolution, "
                "or subtle manipulations can evade CNN spatial artifact detectors."
            ),
        },
        "class_wise_metrics": {
            "real": cls_report_dict.get("real", {}),
            "fake": cls_report_dict.get("fake", {}),
        },
        "artifacts": {
            "confusion_matrix_plot": str(config.CONFUSION_MATRIX_PATH),
            "roc_curve_plot": str(config.ROC_CURVE_PATH) if roc_auc is not None else None,
            "classification_report_txt": str(config.CLASSIFICATION_REPORT_PATH),
            "error_analysis_plot": str(error_plot_path) if error_plot_path else None,
        },
    }

    save_json(report, config.EVALUATION_REPORT_PATH)
    logger.info(
        "Evaluation complete — acc=%.4f, prec=%.4f, rec=%.4f, f1=%.4f, auc=%s",
        acc,
        precision,
        recall,
        f1,
        f"{roc_auc:.4f}" if roc_auc is not None else "N/A",
    )
    return report


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate trained DeepGuard AI CNN on test set.")
    parser.add_argument("--model", type=str, default=str(config.DEFAULT_MODEL_PATH))
    parser.add_argument("--dataset", type=str, default=str(config.DATASET_DIR))
    parser.add_argument("--batch-size", type=int, default=config.DEFAULT_BATCH_SIZE)
    parser.add_argument("--threshold", type=float, default=config.CLASSIFICATION_THRESHOLD)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = _build_cli_parser()
    args = parser.parse_args(argv)
    report = evaluate_model(
        model_path=args.model,
        dataset_dir=args.dataset,
        batch_size=args.batch_size,
        threshold=args.threshold,
    )
    print("Evaluation Report saved to:", config.EVALUATION_REPORT_PATH)
    print("Metrics:", report["metrics"])
    print("Confusion Matrix (TN, FP, FN, TP):", (
        report["confusion_matrix"]["tn"],
        report["confusion_matrix"]["fp"],
        report["confusion_matrix"]["fn"],
        report["confusion_matrix"]["tp"],
    ))


if __name__ == "__main__":
    main()
