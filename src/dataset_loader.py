"""Dataset validation, leakage-free splitting, TensorFlow loading, and statistics."""

from __future__ import annotations

import argparse
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
from sklearn.utils.class_weight import compute_class_weight

import config
from src.preprocessing import build_augmentation_layer, is_valid_image_file
from src.utils import (
    DatasetNotFoundError,
    count_images_in_dir,
    ensure_project_dirs,
    get_logger,
    list_images_recursive,
    save_json,
    set_global_seed,
    sha256_file,
    utc_now_iso,
)

logger = get_logger("deepguard.dataset")

_FRAME_SUFFIX_RE = re.compile(
    r"(?:[_-]?(?:frame|frm|f|img|crop|seq)?\d+)$", re.IGNORECASE
)
_REAL_KEYWORDS = ("real", "original", "authentic", "pristine", "genuine")
_FAKE_KEYWORDS = (
    "fake",
    "manipulated",
    "deepfake",
    "synthetic",
    "altered",
    "forged",
    "deepfakes",
    "face2face",
    "faceswap",
    "neuraltextures",
    "faceshifter",
    "ai_generated",
)


def infer_label_from_path(path: Path) -> Optional[str]:
    """Infer 'real' or 'fake' label from a file's ancestor folder names."""
    parts = [p.lower() for p in path.parts[:-1]]
    for part in reversed(parts):
        if any(tok == part or tok in part for tok in _FAKE_KEYWORDS):
            return "fake"
        if any(tok == part or tok in part for tok in _REAL_KEYWORDS):
            return "real"
    return None


def extract_source_group_id(
    path: Path, root_dir: Optional[Path] = None, content_hash: Optional[str] = None
) -> str:
    """Derive a source/identity group key to prevent frame or duplicate leakage.

    Recognizes:
    - FaceForensics++-style nested video folders (e.g., ``.../001_002/frame_0010.png``).
    - Common video/identity filename prefixes (e.g., ``vid04_frame_12.jpg`` -> ``vid04``).
    - Exact duplicate images when ``content_hash`` is provided.
    """
    rel_parts: Tuple[str, ...] = ()
    if root_dir is not None:
        try:
            rel_parts = path.relative_to(root_dir).parts
        except ValueError:
            rel_parts = path.parts
    else:
        rel_parts = path.parts

    # If nested inside a class folder + video/identity subfolder, use subfolder name.
    if len(rel_parts) >= 3:
        parent_name = rel_parts[-2].lower()
        if not any(k in parent_name for k in _REAL_KEYWORDS + _FAKE_KEYWORDS):
            return f"dir:{parent_name}"

    stem = path.stem.lower()
    # FaceForensics++ pair IDs like 001_002_frame15
    ff_match = re.match(r"^(\d{3})(?:_(\d{3}))?(?:[_-]|$)", stem)
    if ff_match:
        return f"ff:{ff_match.group(1)}"

    # Strip trailing frame numbers such as _frame_0012 or _f10
    base = re.sub(r"[_-]?(?:frame|frm|f)[_-]?\d+$", "", stem, flags=re.IGNORECASE)
    if base != stem and base:
        return f"src:{base}"

    # Fallback: group exact duplicates together by file content hash
    if content_hash:
        return f"hash:{content_hash[:16]}"
    return f"file:{stem}"


def validate_and_index_raw_dataset(
    raw_dir: Path,
    remove_corrupted: bool = False,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, str]]]:
    """Scan raw_dir, infer labels, validate images, and optionally remove bad files."""
    if not raw_dir.is_dir():
        raise DatasetNotFoundError(
            f"Raw dataset directory not found: {raw_dir}. "
            "Place your real/fake image folders inside this directory."
        )

    candidates = [p for p in raw_dir.rglob("*") if p.is_file()]
    valid_records: List[Dict[str, Any]] = []
    skipped_records: List[Dict[str, str]] = []

    for path in sorted(candidates):
        if path.name.startswith(".") or path.suffix.lower() in {".txt", ".csv", ".json", ".md"}:
            continue

        label = infer_label_from_path(path)
        if label is None:
            skipped_records.append(
                {"path": str(path), "reason": "Could not infer real/fake class from path."}
            )
            continue

        if path.suffix.lower() not in config.SUPPORTED_EXTENSIONS:
            skipped_records.append(
                {"path": str(path), "reason": f"Unsupported extension '{path.suffix}'."}
            )
            continue

        ok, err = is_valid_image_file(path)
        if not ok:
            reason = err or "Corrupted or invalid image."
            skipped_records.append({"path": str(path), "reason": reason})
            if remove_corrupted:
                try:
                    path.unlink()
                    logger.warning("Removed corrupted file: %s (%s)", path, reason)
                except OSError as unlink_err:
                    logger.error("Failed to remove %s: %s", path, unlink_err)
            continue

        digest = sha256_file(path)
        group_id = extract_source_group_id(path, root_dir=raw_dir, content_hash=digest)
        valid_records.append(
            {
                "path": path,
                "label": label,
                "label_idx": config.LABEL_TO_INDEX[label],
                "sha256": digest,
                "group_id": group_id,
            }
        )

    return valid_records, skipped_records


def _assign_stratified_group_splits(
    records: List[Dict[str, Any]],
    train_ratio: float = config.TRAIN_SPLIT_RATIO,
    val_ratio: float = config.VAL_SPLIT_RATIO,
    test_ratio: float = config.TEST_SPLIT_RATIO,
    seed: int = config.RANDOM_SEED,
) -> Dict[str, List[Dict[str, Any]]]:
    """Split records into train/validation/test preventing group leakage."""
    total = train_ratio + val_ratio + test_ratio
    if not np.isclose(total, 1.0, atol=1e-4):
        raise ValueError(f"Split ratios must sum to 1.0 (got {total:.4f}).")

    if len(records) < 6:
        raise DatasetNotFoundError(
            f"Need at least 6 valid images to create train/val/test splits (found {len(records)})."
        )

    labels = np.array([r["label_idx"] for r in records])
    groups = np.array([r["group_id"] for r in records])
    unique_groups = np.unique(groups)

    # Deduplicate exact-content hashes within the same label before splitting?
    # Keeping groups intact ensures identical images always land in the same split.
    can_group_split = len(unique_groups) >= 10 and len(np.unique(labels)) == 2

    if can_group_split:
        # Use StratifiedGroupKFold (20 folds -> 5% per fold) to approximate 70:15:15 cleanly.
        n_splits = min(20, max(3, len(unique_groups)))
        sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        indices = np.arange(len(records))
        fold_of = np.full(len(records), -1, dtype=int)
        for fold_idx, (_, test_idx) in enumerate(sgkf.split(indices, labels, groups)):
            fold_of[test_idx] = fold_idx

        n_test_folds = max(1, round(test_ratio * n_splits))
        n_val_folds = max(1, round(val_ratio * n_splits))
        test_folds = set(range(n_test_folds))
        val_folds = set(range(n_test_folds, n_test_folds + n_val_folds))

        splits: Dict[str, List[Dict[str, Any]]] = {
            "train": [],
            "validation": [],
            "test": [],
        }
        for idx, rec in enumerate(records):
            f = fold_of[idx]
            if f in test_folds:
                splits["test"].append(rec)
            elif f in val_folds:
                splits["validation"].append(rec)
            else:
                splits["train"].append(rec)
        # Ensure no split is missing a class; fall back to stratified split if degenerate.
        if all(len(v) > 0 for v in splits.values()):
            return splits

    # Fallback when very few unique groups exist: reproducible stratified split.
    indices = list(range(len(records)))
    stratify_all = labels if min(Counter(labels).values()) >= 2 else None
    train_idx, temp_idx = train_test_split(
        indices,
        train_size=train_ratio,
        random_state=seed,
        stratify=stratify_all,
    )
    temp_labels = labels[temp_idx]
    val_fraction_of_temp = val_ratio / (val_ratio + test_ratio)
    stratify_temp = temp_labels if min(Counter(temp_labels).values()) >= 2 else None
    val_idx, test_idx = train_test_split(
        temp_idx,
        train_size=val_fraction_of_temp,
        random_state=seed,
        stratify=stratify_temp,
    )
    return {
        "train": [records[i] for i in train_idx],
        "validation": [records[i] for i in val_idx],
        "test": [records[i] for i in test_idx],
    }


def _copy_split_files(
    splits: Dict[str, List[Dict[str, Any]]],
    dataset_dir: Path,
    clear_existing: bool = True,
) -> None:
    """Copy organized split files into dataset/{train,validation,test}/{real,fake}."""
    for split_name, items in splits.items():
        for cls in config.CLASS_NAMES:
            target_dir = dataset_dir / split_name / cls
            if clear_existing and target_dir.is_dir():
                for old_file in target_dir.iterdir():
                    if old_file.is_file() and old_file.name != ".gitkeep":
                        old_file.unlink()
            target_dir.mkdir(parents=True, exist_ok=True)

        name_counts: Counter[str] = Counter()
        for item in items:
            src: Path = item["path"]
            cls: str = item["label"]
            target_dir = dataset_dir / split_name / cls
            dest_name = src.name
            if name_counts[f"{cls}/{dest_name}"] > 0 or (target_dir / dest_name).exists():
                dest_name = f"{src.stem}_{item['sha256'][:8]}{src.suffix.lower()}"
            name_counts[f"{cls}/{src.name}"] += 1
            shutil.copy2(src, target_dir / dest_name)


def organize_dataset(
    raw_dir: Path | str,
    dataset_dir: Path | str = config.DATASET_DIR,
    train_ratio: float = config.TRAIN_SPLIT_RATIO,
    val_ratio: float = config.VAL_SPLIT_RATIO,
    test_ratio: float = config.TEST_SPLIT_RATIO,
    seed: int = config.RANDOM_SEED,
    remove_corrupted: bool = False,
    clear_existing: bool = True,
) -> Dict[str, Any]:
    """Validate raw images and split into reproducible leakage-free 70:15:15 folders."""
    set_global_seed(seed)
    raw_path = Path(raw_dir)
    dest_path = Path(dataset_dir)
    ensure_project_dirs()

    logger.info("Scanning and validating images in %s ...", raw_path)
    records, skipped = validate_and_index_raw_dataset(
        raw_path, remove_corrupted=remove_corrupted
    )
    if not records:
        raise DatasetNotFoundError(
            f"No valid labeled real/fake images found in {raw_path}. "
            "Ensure images reside inside folders containing 'real' or 'fake' in their name."
        )

    splits = _assign_stratified_group_splits(
        records,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        seed=seed,
    )
    _copy_split_files(splits, dest_path, clear_existing=clear_existing)

    # Leakage verification across splits using SHA-256 and group IDs
    split_hashes = {s: {r["sha256"] for r in items} for s, items in splits.items()}
    split_groups = {s: {r["group_id"] for r in items} for s, items in splits.items()}
    hash_overlap = (
        len(split_hashes["train"] & split_hashes["validation"])
        + len(split_hashes["train"] & split_hashes["test"])
        + len(split_hashes["validation"] & split_hashes["test"])
    )
    group_overlap = (
        len(split_groups["train"] & split_groups["validation"])
        + len(split_groups["train"] & split_groups["test"])
        + len(split_groups["validation"] & split_groups["test"])
    )

    manifest = {
        "created_at_utc": utc_now_iso(),
        "raw_source_dir": str(raw_path),
        "dataset_dir": str(dest_path),
        "random_seed": seed,
        "ratios": {"train": train_ratio, "validation": val_ratio, "test": test_ratio},
        "total_valid_images": len(records),
        "total_skipped_or_corrupted": len(skipped),
        "removed_corrupted": remove_corrupted,
        "leakage_check": {
            "exact_hash_overlap_across_splits": hash_overlap,
            "source_group_overlap_across_splits": group_overlap,
        },
        "split_counts": {
            s: {
                "real": sum(1 for r in items if r["label"] == "real"),
                "fake": sum(1 for r in items if r["label"] == "fake"),
                "total": len(items),
            }
            for s, items in splits.items()
        },
        "skipped_files_sample": skipped[:50],
    }
    save_json(manifest, config.SPLIT_MANIFEST_PATH)
    compute_and_save_dataset_stats(dest_path, save_plots=True)
    logger.info(
        "Dataset organized successfully: %d valid, %d skipped, hash_overlap=%d, group_overlap=%d.",
        len(records),
        len(skipped),
        hash_overlap,
        group_overlap,
    )
    return manifest


def get_dataset_counts(dataset_dir: Path | str = config.DATASET_DIR) -> Dict[str, Dict[str, int]]:
    """Return actual image counts inside train/validation/test real/fake directories."""
    base = Path(dataset_dir)
    counts: Dict[str, Dict[str, int]] = {}
    for split_name in ("train", "validation", "test"):
        real_n = count_images_in_dir(base / split_name / "real")
        fake_n = count_images_in_dir(base / split_name / "fake")
        counts[split_name] = {
            "real": real_n,
            "fake": fake_n,
            "total": real_n + fake_n,
        }
    return counts


def compute_class_weights_from_counts(
    train_real: int, train_fake: int
) -> Dict[int, float]:
    """Compute balanced sklearn class weights for binary labels (0=real, 1=fake)."""
    if train_real <= 0 or train_fake <= 0:
        return {config.REAL_LABEL: 1.0, config.FAKE_LABEL: 1.0}
    y = np.array([config.REAL_LABEL] * train_real + [config.FAKE_LABEL] * train_fake)
    weights = compute_class_weight(
        class_weight="balanced",
        classes=np.array([config.REAL_LABEL, config.FAKE_LABEL]),
        y=y,
    )
    return {
        config.REAL_LABEL: round(float(weights[0]), 4),
        config.FAKE_LABEL: round(float(weights[1]), 4),
    }


def is_dataset_ready(dataset_dir: Path | str = config.DATASET_DIR) -> Tuple[bool, str]:
    """Check whether train, validation, and test folders contain both real & fake images."""
    counts = get_dataset_counts(dataset_dir)
    missing = []
    for split_name, cls_counts in counts.items():
        for cls in config.CLASS_NAMES:
            if cls_counts[cls] == 0:
                missing.append(f"{split_name}/{cls}")
    if missing:
        return (
            False,
            "Dataset incomplete. Empty folders: " + ", ".join(missing) + ".",
        )
    total = sum(v["total"] for v in counts.values())
    return True, f"Dataset ready with {total} images across train/validation/test splits."


def save_dataset_distribution_plot(
    counts: Dict[str, Dict[str, int]], output_path: Optional[Path] = None
) -> Path:
    """Save a dark-themed grouped bar chart of dataset split & class counts."""
    target_path = Path(output_path) if output_path is not None else config.DATASET_DISTRIBUTION_PATH
    splits = ["train", "validation", "test"]
    real_vals = [counts[s]["real"] for s in splits]
    fake_vals = [counts[s]["fake"] for s in splits]

    x = np.arange(len(splits))
    width = 0.36

    fig, ax = plt.subplots(figsize=(8, 4.8), facecolor="#0b1120")
    ax.set_facecolor("#111827")

    bars_real = ax.bar(x - width / 2, real_vals, width, label="Real", color="#38bdf8")
    bars_fake = ax.bar(x + width / 2, fake_vals, width, label="Fake", color="#8b5cf6")

    for bars in (bars_real, bars_fake):
        for bar in bars:
            h = int(bar.get_height())
            ax.annotate(
                f"{h}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                va="bottom",
                color="#e2e8f0",
                fontsize=9,
            )

    ax.set_xticks(x)
    ax.set_xticklabels([s.capitalize() for s in splits], color="#e2e8f0", fontsize=11)
    ax.set_ylabel("Number of Images", color="#cbd5e1", fontsize=11)
    ax.set_title("DeepGuard AI — Dataset Split Distribution", color="#f8fafc", fontsize=13, pad=12)
    ax.tick_params(axis="y", colors="#94a3b8")
    ax.grid(axis="y", linestyle="--", alpha=0.25, color="#64748b")
    ax.legend(facecolor="#1e293b", edgecolor="#334155", labelcolor="#f8fafc")
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("bottom", "left"):
        ax.spines[spine].set_color("#334155")

    target_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(target_path, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)
    return target_path


def save_dataset_sample_grid(
    dataset_dir: Optional[Path] = None,
    output_path: Optional[Path] = None,
    samples_per_class: int = 4,
) -> Optional[Path]:
    """Save a grid of sample real and fake images from the training split."""
    from PIL import Image

    base_dir = Path(dataset_dir) if dataset_dir is not None else config.DATASET_DIR
    target_path = Path(output_path) if output_path is not None else config.DATASET_SAMPLES_PATH
    real_imgs = list_images_recursive(base_dir / "train" / "real")[:samples_per_class]
    fake_imgs = list_images_recursive(base_dir / "train" / "fake")[:samples_per_class]
    if not real_imgs and not fake_imgs:
        return None

    cols = max(len(real_imgs), len(fake_imgs), 1)
    fig, axes = plt.subplots(2, cols, figsize=(cols * 2.6, 5.6), facecolor="#0b1120")
    if cols == 1:
        axes = np.array(axes).reshape(2, 1)

    for row_idx, (label, paths, color) in enumerate(
        [("REAL", real_imgs, "#38bdf8"), ("FAKE", fake_imgs, "#a78bfa")]
    ):
        for col_idx in range(cols):
            ax = axes[row_idx, col_idx]
            ax.set_facecolor("#0b1120")
            ax.axis("off")
            if col_idx < len(paths):
                try:
                    with Image.open(paths[col_idx]) as im:
                        ax.imshow(im.convert("RGB"))
                    ax.set_title(label, color=color, fontsize=10, fontweight="bold")
                except Exception:
                    ax.text(0.5, 0.5, "Read error", color="#ef4444", ha="center")

    fig.suptitle("Training Set Sample Images", color="#f8fafc", fontsize=13)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(target_path, dpi=140, facecolor=fig.get_facecolor())
    plt.close(fig)
    return target_path


def compute_and_save_dataset_stats(
    dataset_dir: Path | str = config.DATASET_DIR, save_plots: bool = True
) -> Dict[str, Any]:
    """Compute real statistics from dataset folders and persist JSON + plots."""
    base = Path(dataset_dir)
    counts = get_dataset_counts(base)
    ready, status_msg = is_dataset_ready(base)
    total = sum(v["total"] for v in counts.values())
    train_real = counts["train"]["real"]
    train_fake = counts["train"]["fake"]
    class_weights = compute_class_weights_from_counts(train_real, train_fake)

    imbalance_ratio: Optional[float] = None
    if train_real > 0 and train_fake > 0:
        imbalance_ratio = round(max(train_real, train_fake) / min(train_real, train_fake), 3)

    stats = {
        "generated_at_utc": utc_now_iso(),
        "dataset_dir": str(base),
        "is_ready": ready,
        "status_message": status_msg,
        "total_images": total,
        "splits": counts,
        "train_class_weights": {
            "real (0)": class_weights[config.REAL_LABEL],
            "fake (1)": class_weights[config.FAKE_LABEL],
        },
        "train_imbalance_ratio": imbalance_ratio,
        "class_mapping": config.LABEL_TO_INDEX,
    }
    save_json(stats, config.DATASET_STATS_PATH)

    if save_plots and total > 0:
        save_dataset_distribution_plot(counts)
        save_dataset_sample_grid(base)
    return stats


def _load_split_paths_and_labels(split_dir: Path) -> Tuple[List[str], List[int]]:
    """Collect image file paths and integer labels (0=real, 1=fake) for a split."""
    paths: List[str] = []
    labels: List[int] = []
    for cls_name in config.CLASS_NAMES:
        cls_dir = split_dir / cls_name
        cls_label = config.LABEL_TO_INDEX[cls_name]
        for img_path in list_images_recursive(cls_dir):
            paths.append(str(img_path))
            labels.append(cls_label)
    return paths, labels


def create_tf_datasets(
    dataset_dir: Path | str = config.DATASET_DIR,
    image_size: Tuple[int, int] = config.IMAGE_SIZE,
    batch_size: int = config.DEFAULT_BATCH_SIZE,
    seed: int = config.RANDOM_SEED,
    augment_train: bool = True,
):
    """Create normalized tf.data.Dataset objects for train, validation, and test splits.

    Explicitly enforces class mapping ``real -> 0``, ``fake -> 1`` so probabilities
    always correspond to ``P(fake)`` regardless of alphabetical ordering.

    Returns:
        Tuple of (train_ds, val_ds, test_ds, metadata_dict).
    """
    import tensorflow as tf

    base = Path(dataset_dir)
    ready, status_msg = is_dataset_ready(base)
    if not ready:
        raise DatasetNotFoundError(status_msg)

    target_h, target_w = image_size[1], image_size[0]
    augmentation = build_augmentation_layer() if augment_train else None

    def _decode_and_resize(file_path: tf.Tensor, label: tf.Tensor):
        raw = tf.io.read_file(file_path)
        image = tf.io.decode_image(raw, channels=3, expand_animations=False)
        image.set_shape([None, None, 3])
        image = tf.image.resize(image, [target_h, target_w], method="bilinear")
        image = tf.cast(image, tf.float32) / config.NORMALIZATION_DIVISOR
        image = tf.clip_by_value(image, 0.0, 1.0)
        return image, tf.cast(label, tf.float32)

    def _make_ds(split_name: str, shuffle: bool, apply_aug: bool):
        paths, labels = _load_split_paths_and_labels(base / split_name)
        ds = tf.data.Dataset.from_tensor_slices((paths, labels))
        if shuffle:
            ds = ds.shuffle(buffer_size=len(paths), seed=seed, reshuffle_each_iteration=True)
        ds = ds.map(_decode_and_resize, num_parallel_calls=tf.data.AUTOTUNE)
        ds = ds.batch(batch_size)
        if apply_aug and augmentation is not None:
            ds = ds.map(
                lambda x, y: (tf.clip_by_value(augmentation(x, training=True), 0.0, 1.0), y),
                num_parallel_calls=tf.data.AUTOTUNE,
            )
        ds = ds.prefetch(tf.data.AUTOTUNE)
        return ds, paths, labels

    train_ds, train_paths, train_labels = _make_ds("train", shuffle=True, apply_aug=True)
    val_ds, val_paths, val_labels = _make_ds("validation", shuffle=False, apply_aug=False)
    test_ds, test_paths, test_labels = _make_ds("test", shuffle=False, apply_aug=False)

    train_counts = Counter(train_labels)
    class_weights = compute_class_weights_from_counts(
        train_counts[config.REAL_LABEL], train_counts[config.FAKE_LABEL]
    )

    meta = {
        "train_size": len(train_paths),
        "validation_size": len(val_paths),
        "test_size": len(test_paths),
        "test_paths": test_paths,
        "test_labels": test_labels,
        "class_weights": class_weights,
        "class_mapping": config.LABEL_TO_INDEX,
    }
    return train_ds, val_ds, test_ds, meta


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="DeepGuard AI dataset preparation & statistics CLI."
    )
    parser.add_argument(
        "--source",
        type=str,
        default=None,
        help="Path to raw dataset folder containing real/ and fake/ subdirectories.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=str(config.DATASET_DIR),
        help="Destination dataset directory (default: ./dataset).",
    )
    parser.add_argument(
        "--organize",
        action="store_true",
        help="Validate raw images and split into reproducible 70:15:15 train/val/test folders.",
    )
    parser.add_argument(
        "--remove-corrupted",
        action="store_true",
        help="Delete corrupted image files found inside --source.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=config.RANDOM_SEED,
        help="Random seed for reproducible splitting.",
    )
    parser.add_argument(
        "--stats",
        action="store_true",
        help="Compute and save statistics/plots for the organized dataset.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = _build_cli_parser()
    args = parser.parse_args(argv)

    if args.organize:
        if not args.source:
            parser.error("--source is required when using --organize.")
        manifest = organize_dataset(
            raw_dir=args.source,
            dataset_dir=args.output,
            seed=args.seed,
            remove_corrupted=args.remove_corrupted,
        )
        print("Split manifest saved to:", config.SPLIT_MANIFEST_PATH)
        print("Split counts:", manifest["split_counts"])
        print("Leakage check:", manifest["leakage_check"])
    elif args.stats:
        stats = compute_and_save_dataset_stats(args.output, save_plots=True)
        print("Dataset stats saved to:", config.DATASET_STATS_PATH)
        print(stats["status_message"])
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
