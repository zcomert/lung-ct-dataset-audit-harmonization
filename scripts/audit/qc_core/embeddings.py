"""Embedding extraction utilities."""

from __future__ import annotations

import hashlib
import logging
from dataclasses import asdict
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd

from qc_core.config import EmbeddingConfig

try:
    import torch
    import timm
except Exception:  # pragma: no cover
    torch = None
    timm = None


def _cache_key(path: Path) -> str:
    stat = path.stat()
    key = f"{path.resolve()}|{stat.st_size}|{stat.st_mtime}"
    return hashlib.md5(key.encode("utf-8")).hexdigest()


def _load_image(path: Path, image_size: int) -> Optional[np.ndarray]:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        return None
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (image_size, image_size), interpolation=cv2.INTER_AREA)
    return img


def _simple_embedding(img: np.ndarray, size: int = 32) -> np.ndarray:
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    resized = cv2.resize(gray, (size, size), interpolation=cv2.INTER_AREA)
    emb = resized.astype(np.float32).ravel() / 255.0
    return emb


class _TimmEmbedder:
    def __init__(self, model_name: str, device: str) -> None:
        if timm is None or torch is None:
            raise ModuleNotFoundError("timm and torch are required for timm embeddings")
        self.device = torch.device(device)
        self.model = timm.create_model(model_name, pretrained=True, num_classes=0)
        self.model.eval()
        self.model.to(self.device)

    def __call__(self, images: np.ndarray) -> np.ndarray:
        if torch is None:
            raise ModuleNotFoundError("torch is required for timm embeddings")
        imgs = images.astype(np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        imgs = (imgs - mean) / std
        imgs = np.transpose(imgs, (0, 3, 1, 2))
        tensor = torch.from_numpy(imgs).to(self.device)
        with torch.no_grad():
            feats = self.model(tensor)
        return feats.cpu().numpy()


def _stratified_sample(
    df: pd.DataFrame, cols: Optional[List[str]], max_samples: Optional[int], seed: int
) -> pd.DataFrame:
    if max_samples is None or max_samples <= 0:
        return df
    if max_samples >= len(df):
        return df
    if not cols:
        return df.sample(n=max_samples, random_state=seed)

    groups = list(df.groupby(cols, sort=True))
    per_group = max(1, max_samples // len(groups))
    samples = []
    for _, group in groups:
        if len(group) > per_group:
            samples.append(group.sample(n=per_group, random_state=seed))
        else:
            samples.append(group)
    sampled = pd.concat(samples, ignore_index=True)
    if len(sampled) > max_samples:
        sampled = sampled.sample(n=max_samples, random_state=seed)
    return sampled


def get_embeddings(
    df: pd.DataFrame,
    datasets_root: Optional[Path],
    config: EmbeddingConfig,
    logger: Optional[logging.Logger] = None,
) -> Tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    if logger:
        logger.info("Embedding config: %s", asdict(config))

    df = df.copy()
    df["dataset_name"] = df["dataset_name"].astype(str)
    df["file_path"] = df["file_path"].astype(str)

    if "full_path" not in df.columns:
        if datasets_root is None:
            raise ValueError("datasets_root required for relative file paths")
        df["full_path"] = [
            str((datasets_root / d / Path(p)).resolve())
            for d, p in zip(df["dataset_name"], df["file_path"])
        ]

    df = _stratified_sample(df, config.stratify_cols, config.max_samples, config.seed)
    if logger:
        logger.info("Using %d samples for embeddings", len(df))

    cache_dir = Path(config.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    use_timm = config.use_timm and timm is not None and torch is not None
    embedder = None
    if use_timm:
        embedder = _TimmEmbedder(config.model_name, config.device)
    elif logger:
        logger.warning("timm/torch not available; using simple embeddings")

    embeddings: List[np.ndarray] = []
    labels: List[str] = []
    meta_rows: List[dict] = []

    batch_imgs: List[np.ndarray] = []
    batch_meta: List[dict] = []

    def flush_batch() -> None:
        if not batch_imgs:
            return
        imgs = np.stack(batch_imgs, axis=0)
        if embedder is not None:
            batch_embeddings = embedder(imgs)
        else:
            batch_embeddings = np.stack([_simple_embedding(img) for img in batch_imgs], axis=0)
        for emb, meta in zip(batch_embeddings, batch_meta):
            embeddings.append(emb)
            labels.append(meta["dataset_name"])
            meta_rows.append(meta)
        batch_imgs.clear()
        batch_meta.clear()

    for _, row in df.iterrows():
        path = Path(row["full_path"])
        if not path.exists():
            continue
        cache_key = _cache_key(path)
        cache_path = cache_dir / f"emb_{cache_key}.npy"
        if cache_path.exists():
            emb = np.load(cache_path)
            embeddings.append(emb)
            labels.append(row["dataset_name"])
            meta_rows.append(
                {
                    "dataset_name": row["dataset_name"],
                    "file_path": row["file_path"],
                    "full_path": row["full_path"],
                    "cached": True,
                }
            )
            continue

        img = _load_image(path, config.image_size)
        if img is None:
            continue
        batch_imgs.append(img)
        batch_meta.append(
            {
                "dataset_name": row["dataset_name"],
                "file_path": row["file_path"],
                "full_path": row["full_path"],
                "cached": False,
                "cache_path": str(cache_path),
            }
        )

        if len(batch_imgs) >= config.batch_size:
            flush_batch()

    flush_batch()

    for meta, emb in zip(meta_rows, embeddings):
        cache_path = meta.get("cache_path")
        if cache_path and not Path(cache_path).exists():
            np.save(cache_path, emb)

    if not embeddings:
        return np.empty((0, 1)), np.array([]), pd.DataFrame(meta_rows)

    emb_array = np.stack(embeddings, axis=0)
    label_array = np.array(labels)
    meta_df = pd.DataFrame(meta_rows)
    return emb_array, label_array, meta_df
