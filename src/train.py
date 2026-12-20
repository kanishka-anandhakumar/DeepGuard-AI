"""End-to-end CNN training pipeline with checkpointing, resumption, and plotting."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import tensorflow as tf

import config
from src.dataset_loader import (
    compute_and_save_dataset_stats,
    create_tf_datasets,
)
from src.model import (
    build_model,
    compile_model,
    load_trained_model,
    save_model_metadata,
)
from src.utils import (
    configure_tensorflow_runtime,
    ensure_project_dirs,
    get_logger,
    load_json,
    save_json,
    set_global_seed,
    utc_now_iso,
)

logger = get_logger("deepguard.train")


class _TrainingStateCallback(tf.keras.callbacks.Callback):
    """Persist epoch progress so interrupted training can be resumed accurately."""

    def __init__(self, state_path: Path, model_path: Path, start_epoch: int) -> None:
        super().__init__()
        self.state_path = state_path
        self.model_path = model_path
        self.start_epoch = start_epoch

    def on_epoch_end(self, epoch: int, logs: Optional[Dict[str, float]] = None) -> None:
        logs = logs or {}
        save_json(
            {
                "updated_at_utc": utc_now_iso(),
                "model_path": str(self.model_path),
                "last_completed_epoch": int(epoch + 1),
                "latest_logs": {k: float(v) for k, v in logs.items()},
            },
            self.state_path,
        )


def _merge_history(
    previous: Optional[Dict[str, List[float]]],
    new_history: Dict[str, List[float]],
) -> Dict[str, List[float]]:
    """Append new epoch metrics onto an existing history dictionary."""
    if not previous:
        return {k: [float(v) for v in vals] for k, vals in new_history.items()}
    merged: Dict[str, List[float]] = {}
    all_keys = set(previous.keys()) | set(new_history.keys())
    for key in all_keys:
        prev_vals = [float(v) for v in previous.get(key, [])]
        new_vals = [float(v) for v in new_history.get(key, [])]
        merged[key] = prev_vals + new_vals
    return merged


def save_training_curves(
    history: Dict[str, List[float]],
    output_path: Optional[Path] = None,
) -> Path:
    """Plot and save training vs validation accuracy and loss curves."""
    target_path = Path(output_path) if output_path is not None else config.TRAINING_CURVES_PATH
    epochs = range(1, len(history.get("loss", [])) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), facecolor="#0b1120")

    # Accuracy subplot
    ax_acc = axes[0]
    ax_acc.set_facecolor("#111827")
    if "accuracy" in history:
        ax_acc.plot(epochs, history["accuracy"], label="Train Accuracy", color="#38bdf8", linewidth=2.2)
    if "val_accuracy" in history:
        ax_acc.plot(epochs, history["val_accuracy"], label="Val Accuracy", color="#a78bfa", linewidth=2.2)
    ax_acc.set_title("Model Accuracy", color="#f8fafc", fontsize=13, pad=10)
    ax_acc.set_xlabel("Epoch", color="#cbd5e1")
    ax_acc.set_ylabel("Accuracy", color="#cbd5e1")
    ax_acc.set_ylim(0.0, 1.05)
    ax_acc.grid(True, linestyle="--", alpha=0.25, color="#64748b")
    ax_acc.tick_params(colors="#94a3b8")
    ax_acc.legend(facecolor="#1e293b", edgecolor="#334155", labelcolor="#f8fafc")

    # Loss subplot
    ax_loss = axes[1]
    ax_loss.set_facecolor("#111827")
    if "loss" in history:
        ax_loss.plot(epochs, history["loss"], label="Train Loss", color="#38bdf8", linewidth=2.2)
    if "val_loss" in history:
        ax_loss.plot(epochs, history["val_loss"], label="Val Loss", color="#f472b6", linewidth=2.2)
    ax_loss.set_title("Model Loss (Binary Cross-Entropy)", color="#f8fafc", fontsize=13, pad=10)
    ax_loss.set_xlabel("Epoch", color="#cbd5e1")
    ax_loss.set_ylabel("Loss", color="#cbd5e1")
    ax_loss.grid(True, linestyle="--", alpha=0.25, color="#64748b")
    ax_loss.tick_params(colors="#94a3b8")
    ax_loss.legend(facecolor="#1e293b", edgecolor="#334155", labelcolor="#f8fafc")

    for ax in axes:
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
        for spine in ("bottom", "left"):
            ax.spines[spine].set_color("#334155")

    fig.suptitle("DeepGuard AI — Training & Validation Curves", color="#f8fafc", fontsize=14, y=0.99)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(target_path, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)
    return target_path


def train_model(
    dataset_dir: Path | str = config.DATASET_DIR,
    model_path: Path | str = config.DEFAULT_MODEL_PATH,
    epochs: int = config.DEFAULT_EPOCHS,
    batch_size: int = config.DEFAULT_BATCH_SIZE,
    learning_rate: float = config.DEFAULT_LEARNING_RATE,
    image_size: int = config.IMAGE_WIDTH,
    augment_train: bool = True,
    use_class_weights: bool = True,
    resume: bool = False,
    seed: int = config.RANDOM_SEED,
    early_stopping_patience: int = config.EARLY_STOPPING_PATIENCE,
    history_path: Path | str = config.TRAINING_HISTORY_PATH,
    curves_path: Path | str = config.TRAINING_CURVES_PATH,
    arch: str = "custom_cnn",
    fine_tune_epochs: int = 0,
    fine_tune_lr: float = 1e-4,
    fine_tune_layers: int = 30,
) -> Dict[str, Any]:
    """Run the full CNN training pipeline on real/fake datasets and persist artifacts."""
    ensure_project_dirs()
    set_global_seed(seed)
    runtime = configure_tensorflow_runtime()
    logger.info(
        "Compute device: %s (GPUs=%d, TF=%s)",
        runtime["device_type"],
        runtime["gpu_count"],
        runtime["tensorflow_version"],
    )

    target_size = (image_size, image_size)
    input_shape = (image_size, image_size, config.IMAGE_CHANNELS)
    model_file = Path(model_path)
    model_file.parent.mkdir(parents=True, exist_ok=True)
    history_file = Path(history_path)
    curves_file = Path(curves_path)

    # Refresh real dataset stats & plots
    compute_and_save_dataset_stats(dataset_dir, save_plots=True)

    train_ds, val_ds, _test_ds, ds_meta = create_tf_datasets(
        dataset_dir=dataset_dir,
        image_size=target_size,
        batch_size=batch_size,
        seed=seed,
        augment_train=augment_train,
    )
    logger.info(
        "Loaded splits — train: %d, validation: %d, test: %d | class weights: %s",
        ds_meta["train_size"],
        ds_meta["validation_size"],
        ds_meta["test_size"],
        ds_meta["class_weights"],
    )

    initial_epoch = 0
    previous_history: Optional[Dict[str, List[float]]] = None

    if resume and model_file.is_file():
        logger.info("Resuming training from checkpoint: %s", model_file)
        model = load_trained_model(model_file)
        compile_model(model, learning_rate=learning_rate)
        state = load_json(config.TRAINING_STATE_PATH)
        if state and state.get("model_path") == str(model_file):
            initial_epoch = int(state.get("last_completed_epoch", 0))
        previous_history = load_json(history_file)
        if initial_epoch >= epochs:
            logger.info(
                "Requested epochs (%d) <= already completed (%d); extending to %d.",
                epochs,
                initial_epoch,
                initial_epoch + epochs,
            )
            epochs = initial_epoch + epochs
    else:
        if resume and not model_file.is_file():
            logger.warning(
                "--resume requested but '%s' does not exist; starting fresh training.",
                model_file,
            )
        model = build_model(
            arch=arch, input_shape=input_shape, learning_rate=learning_rate
        )

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(model_file),
            monitor="val_loss",
            mode="min",
            save_best_only=True,
            verbose=1,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            mode="min",
            patience=early_stopping_patience,
            min_delta=config.EARLY_STOPPING_MIN_DELTA,
            restore_best_weights=True,
            verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            mode="min",
            factor=config.REDUCE_LR_FACTOR,
            patience=config.REDUCE_LR_PATIENCE,
            min_lr=config.REDUCE_LR_MIN_LR,
            verbose=1,
        ),
        _TrainingStateCallback(
            state_path=config.TRAINING_STATE_PATH,
            model_path=model_file,
            start_epoch=initial_epoch,
        ),
    ]

    class_weight = ds_meta["class_weights"] if use_class_weights else None
    history_obj = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        initial_epoch=initial_epoch,
        callbacks=callbacks,
        class_weight=class_weight,
        verbose=1,
    )

    merged_history = _merge_history(previous_history, history_obj.history)

    # Optional Stage 2 fine-tuning for transfer-learning backbones (e.g., MobileNetV2)
    if fine_tune_epochs > 0 and arch.lower() in ("mobilenetv2", "mobilenet"):
        if model_file.is_file():
            model = load_trained_model(model_file)
        # Unfreeze only the top N layers of the backbone (keeping BatchNorm frozen for stability)
        trainable_candidates = [
            l for l in model.layers
            if l.name not in ("input_image", "mobilenet_rescale")
            and not isinstance(l, tf.keras.layers.BatchNormalization)
        ]
        cutoff = max(0, len(trainable_candidates) - fine_tune_layers)
        for idx, layer in enumerate(trainable_candidates):
            layer.trainable = idx >= cutoff
        compile_model(model, learning_rate=fine_tune_lr)
        start_ft = len(merged_history.get("loss", []))
        logger.info(
            "Stage 2 fine-tuning top %d layers for %d epochs at lr=%g",
            fine_tune_layers,
            fine_tune_epochs,
            fine_tune_lr,
        )
        ft_hist = model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=start_ft + fine_tune_epochs,
            initial_epoch=start_ft,
            callbacks=callbacks,
            class_weight=class_weight,
            verbose=1,
        )
        merged_history = _merge_history(merged_history, ft_hist.history)

    save_json(merged_history, history_file)
    save_training_curves(merged_history, output_path=curves_file)

    # Guarantee best model exists on disk even if val_loss stayed NaN/identical
    if not model_file.is_file():
        model.save(str(model_file))

    best_val_loss = min(merged_history["val_loss"]) if merged_history.get("val_loss") else None
    best_val_acc = (
        max(merged_history["val_accuracy"]) if merged_history.get("val_accuracy") else None
    )

    save_model_metadata(
        model=model,
        model_path=model_file,
        extra={
            "training_completed_at_utc": utc_now_iso(),
            "compute_runtime": runtime,
            "hyperparameters": {
                "architecture": arch,
                "epochs_completed": len(merged_history.get("loss", [])),
                "fine_tune_epochs": fine_tune_epochs,
                "batch_size": batch_size,
                "learning_rate": learning_rate,
                "image_size": image_size,
                "augment_train": augment_train,
                "use_class_weights": use_class_weights,
                "class_weights": ds_meta["class_weights"] if use_class_weights else None,
                "seed": seed,
            },
            "dataset_sizes": {
                "train": ds_meta["train_size"],
                "validation": ds_meta["validation_size"],
                "test": ds_meta["test_size"],
            },
            "best_val_loss": float(best_val_loss) if best_val_loss is not None else None,
            "best_val_accuracy": float(best_val_acc) if best_val_acc is not None else None,
        },
    )

    summary = {
        "model_path": str(model_file),
        "history_path": str(history_file),
        "curves_path": str(curves_file),
        "epochs_completed": len(merged_history.get("loss", [])),
        "best_val_loss": float(best_val_loss) if best_val_loss is not None else None,
        "best_val_accuracy": float(best_val_acc) if best_val_acc is not None else None,
        "runtime": runtime,
    }
    logger.info("Training complete. Summary: %s", summary)
    return summary


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train the DeepGuard AI custom CNN.")
    parser.add_argument("--dataset", type=str, default=str(config.DATASET_DIR))
    parser.add_argument("--model-out", type=str, default=str(config.DEFAULT_MODEL_PATH))
    parser.add_argument("--epochs", type=int, default=config.DEFAULT_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=config.DEFAULT_BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=config.DEFAULT_LEARNING_RATE)
    parser.add_argument("--image-size", type=int, default=config.IMAGE_WIDTH)
    parser.add_argument("--no-augment", action="store_true")
    parser.add_argument("--no-class-weights", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--seed", type=int, default=config.RANDOM_SEED)
    parser.add_argument(
        "--arch",
        type=str,
        default="custom_cnn",
        choices=["custom_cnn", "mobilenetv2"],
        help="Model architecture: 'custom_cnn' (from scratch) or 'mobilenetv2' (ImageNet transfer learning).",
    )
    parser.add_argument("--fine-tune-epochs", type=int, default=0)
    parser.add_argument("--fine-tune-lr", type=float, default=1e-4)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = _build_cli_parser()
    args = parser.parse_args(argv)
    train_model(
        dataset_dir=args.dataset,
        model_path=args.model_out,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        image_size=args.image_size,
        augment_train=not args.no_augment,
        use_class_weights=not args.no_class_weights,
        resume=args.resume,
        seed=args.seed,
        arch=args.arch,
        fine_tune_epochs=args.fine_tune_epochs,
        fine_tune_lr=args.fine_tune_lr,
    )


if __name__ == "__main__":
    main()
