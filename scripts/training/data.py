"""Manifest building and PyTorch Dataset/DataLoader for cnn-experiments.

Five experimental configs (plan-cnn-2.md §3.1):
    C1 chest-ct-scan-native    : native split, 4-class
    C2 kaggle-ct-native        : native split, 3-class (no LCLC)
    C3 iq-othnccd-stratified   : seed-stratified 70/15/15, 3-class clinical
    C4 lung-cancer-stratified  : seed-stratified 70/15/15, 5-class
    C5 harmonized              : pre-built leakage-controlled split, 4-class

Manifest schema (CSV columns):
    file_path        absolute path to image
    relative_path    relative to project root
    raw_label        original folder name
    canonical_label  mapped 4-class / 3-class / 5-class label
    split            train / valid / test
    seed             seed id (or 'fixed' for native/harmonized splits)
    config_id        c1..c5
"""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset

from .utils import get_logger, get_config_entry, project_root

LOGGER = get_logger("cnn-experiments.data")

IMG_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def _walk_class_folders(class_root: Path) -> list[Path]:
    """Return all image file paths directly inside `class_root` (no recursion deeper)."""
    return sorted(p for p in class_root.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTENSIONS)


def _collect_native_split(dataset_cfg: dict, dataset_root: Path) -> list[dict]:
    """Read native train/valid/test folders; map raw -> canonical via canonical_map."""
    canonical_map = dataset_cfg["canonical_map"]
    native = dataset_cfg["native_splits"]
    rows: list[dict] = []
    for split_name, split_dir in native.items():
        split_root = dataset_root / split_dir
        if not split_root.exists():
            LOGGER.warning("Missing split folder: %s", split_root)
            continue
        for class_dir in sorted(p for p in split_root.iterdir() if p.is_dir()):
            raw = class_dir.name
            canon = canonical_map.get(raw)
            if canon is None:
                LOGGER.warning("Unknown raw label '%s' in %s -> skipped", raw, split_root)
                continue
            for img in _walk_class_folders(class_dir):
                rows.append({
                    "file_path": str(img.resolve()),
                    "raw_label": raw,
                    "canonical_label": canon,
                    "split": split_name,
                })
    return rows


def _collect_no_split(dataset_cfg: dict, dataset_root: Path) -> list[dict]:
    """Datasets without native splits: emit one record per image with split=unassigned."""
    canonical_map = dataset_cfg["canonical_map"]
    rows: list[dict] = []
    for class_dir in sorted(p for p in dataset_root.iterdir() if p.is_dir()):
        raw = class_dir.name
        canon = canonical_map.get(raw)
        if canon is None:
            LOGGER.warning("Unknown raw label '%s' in %s -> skipped", raw, dataset_root)
            continue
        for img in _walk_class_folders(class_dir):
            rows.append({
                "file_path": str(img.resolve()),
                "raw_label": raw,
                "canonical_label": canon,
                "split": "unassigned",
            })
    return rows


def _filter_by_label_space(rows: list[dict], label_space: list[str]) -> list[dict]:
    """Keep only rows whose canonical_label is in the target label_space."""
    keep = set(label_space)
    return [r for r in rows if r["canonical_label"] in keep]


def _stratified_split_70_15_15(rows: list[dict], seed: int) -> list[dict]:
    """Stratified 70/15/15 split based on canonical_label."""
    if not rows:
        return rows
    df = pd.DataFrame(rows)
    labels = df["canonical_label"].values
    idx = np.arange(len(df))
    train_idx, temp_idx, _, temp_y = train_test_split(
        idx, labels, test_size=0.30, random_state=seed, stratify=labels
    )
    valid_idx, test_idx = train_test_split(
        temp_idx, test_size=0.50, random_state=seed, stratify=temp_y
    )
    df["split"] = "train"
    df.loc[valid_idx, "split"] = "valid"
    df.loc[test_idx, "split"] = "test"
    return df.to_dict(orient="records")


def _harmonized_from_manifest(dataset_cfg: dict, root: Path, label_space: list[str]) -> list[dict]:
    """Read pre-built harmonized manifest; use is_representative + assigned_split."""
    csv_path = root / dataset_cfg["manifest_csv"]
    df = pd.read_csv(csv_path)
    LOGGER.info("Loaded harmonized manifest: %d total rows", len(df))
    if "is_representative" in df.columns:
        df = df[df["is_representative"] == True]  # noqa: E712
    if "assigned_split" in df.columns:
        df = df[df["assigned_split"].isin(["train", "valid", "test"])]
    label_col = "harmonized_label" if "harmonized_label" in df.columns else "canonical_label"
    df = df[df[label_col].isin(label_space)]

    output_path_col = "output_path" if "output_path" in df.columns else "file_path"
    rows: list[dict] = []
    harmonized_root = root / "ip-1-kalite-analizi"
    for _, r in df.iterrows():
        out_path_value = str(r[output_path_col])
        p = Path(out_path_value)
        if not p.is_absolute():
            p = (harmonized_root / p).resolve()
        rows.append({
            "file_path": str(p),
            "raw_label": str(r[label_col]),
            "canonical_label": str(r[label_col]),
            "split": str(r["assigned_split"]),
        })
    return rows


def build_manifest(config: dict, config_id: str, seed: int | None = None) -> pd.DataFrame:
    """Build a manifest DataFrame for a given config (and seed if applicable)."""
    cfg_entry = get_config_entry(config, config_id)
    ds_name = cfg_entry["dataset"]
    dataset_cfg = config["datasets"][ds_name]
    root = project_root(config)
    dataset_root = root / dataset_cfg["root"]

    if config_id == "c5":
        rows = _harmonized_from_manifest(dataset_cfg, root, cfg_entry["label_space"])
        for r in rows:
            r["seed"] = "fixed"
            r["config_id"] = config_id
    elif cfg_entry["use_native_split"]:
        rows = _collect_native_split(dataset_cfg, dataset_root)
        rows = _filter_by_label_space(rows, cfg_entry["label_space"])
        for r in rows:
            r["seed"] = "fixed"
            r["config_id"] = config_id
    else:
        if seed is None:
            raise ValueError(f"{config_id} requires a seed for stratified split")
        rows = _collect_no_split(dataset_cfg, dataset_root)
        rows = _filter_by_label_space(rows, cfg_entry["label_space"])
        rows = _stratified_split_70_15_15(rows, seed)
        for r in rows:
            r["seed"] = str(seed)
            r["config_id"] = config_id

    df = pd.DataFrame(rows)
    df["relative_path"] = df["file_path"].apply(
        lambda p: str(Path(p).relative_to(root)) if str(p).startswith(str(root)) else p
    )
    cols = ["config_id", "seed", "split", "canonical_label", "raw_label", "relative_path", "file_path"]
    df = df[cols].sort_values(["split", "canonical_label", "file_path"]).reset_index(drop=True)
    return df


# -----------------------------------------------------------------------------
# Dataset / DataLoader (training-time use)
# -----------------------------------------------------------------------------
def _build_label_to_index(label_space: list[str]) -> dict[str, int]:
    return {lab: i for i, lab in enumerate(label_space)}


class LungCTDataset(Dataset):
    """Dataset reading images listed in a manifest DataFrame.

    Pre-loads all images into RAM at init time to eliminate per-batch disk I/O.
    Total dataset is small (~100-200 MB) so this is safe and dramatically
    improves GPU utilization by removing the I/O bottleneck.

    Args:
        manifest: DataFrame with columns file_path, canonical_label, split.
        split: which split to keep.
        label_to_index: mapping from canonical label to integer.
        transform: torchvision transform applied to PIL Image.
    """

    def __init__(
        self,
        manifest: pd.DataFrame,
        split: str,
        label_to_index: dict[str, int],
        transform=None,
    ) -> None:
        df = manifest[manifest["split"] == split].reset_index(drop=True)
        self.paths = df["file_path"].tolist()
        self.labels = [label_to_index[l] for l in df["canonical_label"].tolist()]
        self.transform = transform
        # Pre-load all images into RAM to avoid per-batch disk I/O
        LOGGER.info("Pre-loading %d images for split=%s into RAM...", len(self.paths), split)
        self._images: list[Image.Image] = []
        for p in self.paths:
            self._images.append(Image.open(p).convert("RGB"))
        LOGGER.info("Pre-load complete for split=%s (%d images)", split, len(self._images))

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int):
        img = self._images[idx].copy()
        if self.transform is not None:
            img = self.transform(img)
        return img, self.labels[idx]


def build_transforms(input_size: int, mean: list[float], std: list[float], aug_cfg: dict | None):
    """Return (train_transform, eval_transform). Local import keeps utils GPU-free."""
    from torchvision import transforms

    eval_tf = transforms.Compose([
        transforms.Resize((input_size, input_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])
    if aug_cfg is None:
        return eval_tf, eval_tf

    train_ops = [transforms.Resize((input_size, input_size))]
    if aug_cfg.get("horizontal_flip", 0) > 0:
        train_ops.append(transforms.RandomHorizontalFlip(p=aug_cfg["horizontal_flip"]))
    if aug_cfg.get("rotation_deg", 0) > 0:
        train_ops.append(transforms.RandomRotation(degrees=aug_cfg["rotation_deg"]))
    if aug_cfg.get("brightness_jitter", 0) > 0:
        train_ops.append(transforms.ColorJitter(brightness=aug_cfg["brightness_jitter"]))
    train_ops += [
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ]
    return transforms.Compose(train_ops), eval_tf


def make_dataloaders(
    config: dict,
    manifest: pd.DataFrame,
    label_space: list[str],
):
    """Return dict{split: DataLoader} plus label_to_index and class counts (train)."""
    tcfg = config["training"]
    label_to_index = _build_label_to_index(label_space)
    train_tf, eval_tf = build_transforms(
        tcfg["input_size"], tcfg["normalize_mean"], tcfg["normalize_std"], tcfg.get("augmentation")
    )

    loaders: dict[str, DataLoader] = {}
    class_counts: dict[str, int] | None = None
    for split in ("train", "valid", "test"):
        tf = train_tf if split == "train" else eval_tf
        ds = LungCTDataset(manifest, split, label_to_index, transform=tf)
        if len(ds) == 0:
            LOGGER.warning("Empty dataset for split=%s", split)
        nw = int(tcfg["num_workers"])
        loader_kwargs = dict(
            batch_size=tcfg["batch_size"],
            shuffle=(split == "train"),
            num_workers=nw,
            pin_memory=tcfg.get("pin_memory", True),
            drop_last=False,
        )
        if nw > 0:
            loader_kwargs["persistent_workers"] = bool(tcfg.get("persistent_workers", False))
            loader_kwargs["prefetch_factor"] = int(tcfg.get("prefetch_factor", 2))
        loaders[split] = DataLoader(ds, **loader_kwargs)
        if split == "train":
            counts = (
                manifest[manifest["split"] == "train"]["canonical_label"].value_counts().to_dict()
            )
            class_counts = {lab: int(counts.get(lab, 0)) for lab in label_space}

    return loaders, label_to_index, class_counts


def class_weights_from_counts(class_counts: dict[str, int], label_space: list[str]) -> np.ndarray:
    """Return inverse-frequency weights aligned with label_space order (CrossEntropy weight)."""
    counts = np.array([max(class_counts.get(l, 0), 1) for l in label_space], dtype=np.float64)
    n = counts.sum()
    k = len(label_space)
    weights = n / (k * counts)
    return weights.astype(np.float32)
