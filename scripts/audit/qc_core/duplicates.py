"""Duplicate detection utilities."""

from __future__ import annotations

import hashlib
import logging
from dataclasses import asdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd

from qc_core.config import DuplicateConfig
from qc_core.utils import safe_gray


def compute_md5(path: Path, chunk_size: int = 8192) -> str:
    md5 = hashlib.md5()
    with path.open("rb") as handle:
        while True:
            data = handle.read(chunk_size)
            if not data:
                break
            md5.update(data)
    return md5.hexdigest()


def _hash_bits_to_int(bits: np.ndarray) -> int:
    value = 0
    for bit in bits.flatten():
        value = (value << 1) | int(bit)
    return value


def average_hash(img_gray: np.ndarray, hash_size: int = 8) -> int:
    if img_gray.size == 0:
        return 0
    resized = cv2.resize(img_gray, (hash_size, hash_size), interpolation=cv2.INTER_AREA)
    mean = resized.mean()
    bits = resized > mean
    return _hash_bits_to_int(bits)


def phash(img_gray: np.ndarray, hash_size: int = 32) -> int:
    if img_gray.size == 0:
        return 0
    resized = cv2.resize(img_gray, (hash_size, hash_size), interpolation=cv2.INTER_AREA)
    dct = cv2.dct(resized.astype(np.float32))
    dct_low = dct[:8, :8]
    med = np.median(dct_low[1:, 1:])
    bits = dct_low > med
    return _hash_bits_to_int(bits)


def hamming_distance(a: int, b: int) -> int:
    value = a ^ b
    try:
        return int(value.bit_count())
    except AttributeError:
        return int(bin(value).count("1"))


def _resolve_full_paths(df: pd.DataFrame, datasets_root: Optional[Path]) -> List[Path]:
    paths = []
    for dataset_name, rel_path in zip(df["dataset_name"], df["file_path"]):
        path = Path(str(rel_path))
        if path.is_absolute():
            paths.append(path)
        else:
            if datasets_root is None:
                raise ValueError("datasets_root required for relative file_path values.")
            paths.append(datasets_root / str(dataset_name) / path)
    return paths


def _build_clusters(hash_values: List[int]) -> Dict[int, List[int]]:
    clusters: Dict[int, List[int]] = {}
    for idx, value in enumerate(hash_values):
        clusters.setdefault(value, []).append(idx)
    return clusters


def _near_duplicate_clusters(
    hash_values: List[int],
    threshold: int,
    logger: Optional[logging.Logger],
    max_items: int = 2000,
) -> List[List[int]]:
    if threshold <= 0:
        return []
    n = len(hash_values)
    if n > max_items:
        if logger:
            logger.warning("Skipping near-duplicate search for %d items (limit=%d)", n, max_items)
        return []
    clusters: List[List[int]] = []
    visited = set()
    for i in range(n):
        if i in visited:
            continue
        cluster = [i]
        for j in range(i + 1, n):
            if hamming_distance(hash_values[i], hash_values[j]) <= threshold:
                cluster.append(j)
                visited.add(j)
        if len(cluster) > 1:
            clusters.append(cluster)
    return clusters


def find_duplicates(
    df: pd.DataFrame,
    datasets_root: Optional[Path] = None,
    config: Optional[DuplicateConfig] = None,
    logger: Optional[logging.Logger] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    if config is None:
        config = DuplicateConfig()
    if logger:
        logger.info("Duplicate config: %s", asdict(config))

    df = df.copy()
    df["dataset_name"] = df["dataset_name"].astype(str)
    df["file_path"] = df["file_path"].astype(str)
    df["split"] = df["split"].astype(str) if "split" in df.columns else "unspecified"

    full_paths = _resolve_full_paths(df, datasets_root)
    md5_hashes: List[str] = []
    ahash_vals: List[int] = []
    phash_vals: List[int] = []

    for path in full_paths:
        if not path.exists():
            md5_hashes.append("")
            ahash_vals.append(0)
            phash_vals.append(0)
            continue
        md5_hashes.append(compute_md5(path))
        img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if img is None:
            ahash_vals.append(0)
            phash_vals.append(0)
            continue
        gray = safe_gray(img)
        ahash_vals.append(average_hash(gray, hash_size=config.hash_size))
        phash_vals.append(phash(gray, hash_size=config.phash_size))

    df["md5"] = md5_hashes
    df["ahash"] = ahash_vals
    df["phash"] = phash_vals

    detail_rows: List[Dict[str, str]] = []

    md5_clusters = _build_clusters(df["md5"].tolist())
    md5_dup_clusters = {k: v for k, v in md5_clusters.items() if k and len(v) > 1}

    phash_clusters = _build_clusters(df["phash"].tolist())
    phash_dup_clusters = {k: v for k, v in phash_clusters.items() if k and len(v) > 1}

    near_clusters = _near_duplicate_clusters(
        df["phash"].tolist(), config.hamming_threshold, logger
    )

    def record_clusters(clusters: Dict[int, List[int]], method: str) -> None:
        for cluster_id, indices in enumerate(clusters.values(), start=1):
            for idx in indices:
                detail_rows.append(
                    {
                        "method": method,
                        "cluster_id": f"{method}_{cluster_id}",
                        "dataset_name": df.at[idx, "dataset_name"],
                        "file_path": df.at[idx, "file_path"],
                        "split": df.at[idx, "split"],
                        "hash": str(df.at[idx, method]),
                    }
                )

    record_clusters(md5_dup_clusters, "md5")
    record_clusters(phash_dup_clusters, "phash")

    for cluster_id, indices in enumerate(near_clusters, start=1):
        for idx in indices:
            detail_rows.append(
                {
                    "method": "phash_near",
                    "cluster_id": f"phash_near_{cluster_id}",
                    "dataset_name": df.at[idx, "dataset_name"],
                    "file_path": df.at[idx, "file_path"],
                    "split": df.at[idx, "split"],
                    "hash": str(df.at[idx, "phash"]),
                }
            )

    detail_df = pd.DataFrame(detail_rows)

    def leakage_counts(cluster_map: Dict[int, List[int]]) -> Tuple[int, int]:
        leakage_clusters = 0
        leakage_images = 0
        for indices in cluster_map.values():
            splits = set(df.loc[indices, "split"].dropna().tolist())
            if len(splits) > 1:
                leakage_clusters += 1
                leakage_images += len(indices)
        return leakage_clusters, leakage_images

    summary_rows: List[Dict[str, int]] = []
    for dataset_name, group in df.groupby("dataset_name", sort=True):
        idxs = group.index.tolist()
        md5_cluster_map = {
            key: [i for i in vals if i in idxs]
            for key, vals in md5_dup_clusters.items()
        }
        md5_cluster_map = {k: v for k, v in md5_cluster_map.items() if len(v) > 1}
        phash_cluster_map = {
            key: [i for i in vals if i in idxs]
            for key, vals in phash_dup_clusters.items()
        }
        phash_cluster_map = {k: v for k, v in phash_cluster_map.items() if len(v) > 1}

        md5_leak_clusters, md5_leak_images = leakage_counts(md5_cluster_map)
        phash_leak_clusters, phash_leak_images = leakage_counts(phash_cluster_map)

        summary_rows.append(
            {
                "dataset_name": dataset_name,
                "total_images": int(len(group)),
                "md5_duplicate_clusters": int(len(md5_cluster_map)),
                "md5_duplicate_images": int(sum(len(v) for v in md5_cluster_map.values())),
                "md5_split_leakage_clusters": int(md5_leak_clusters),
                "md5_split_leakage_images": int(md5_leak_images),
                "phash_duplicate_clusters": int(len(phash_cluster_map)),
                "phash_duplicate_images": int(sum(len(v) for v in phash_cluster_map.values())),
                "phash_split_leakage_clusters": int(phash_leak_clusters),
                "phash_split_leakage_images": int(phash_leak_images),
            }
        )

    summary_df = pd.DataFrame(summary_rows)
    return summary_df, detail_df


def _clusters_at_threshold(
    phash_values: List[int],
    threshold: int,
) -> List[List[int]]:
    """Build pHash near-duplicate clusters at a given Hamming threshold.

    For threshold == 0, returns clusters of byte-identical pHash values
    (i.e. exact pHash matches). For threshold > 0, returns single-link
    clusters built greedily via the same logic as `_near_duplicate_clusters`
    but without the max_items guard (caller is responsible for tractability).
    """
    n = len(phash_values)
    if threshold <= 0:
        groups: Dict[int, List[int]] = {}
        for idx, value in enumerate(phash_values):
            groups.setdefault(value, []).append(idx)
        return [v for v in groups.values() if len(v) > 1]

    clusters: List[List[int]] = []
    visited: set = set()
    for i in range(n):
        if i in visited:
            continue
        cluster = [i]
        for j in range(i + 1, n):
            if j in visited:
                continue
            if hamming_distance(phash_values[i], phash_values[j]) <= threshold:
                cluster.append(j)
                visited.add(j)
        if len(cluster) > 1:
            clusters.append(cluster)
            visited.add(i)
    return clusters


def sensitivity_sweep(
    phash_values: List[int],
    dataset_names: List[str],
    md5_hashes: Optional[List[str]] = None,
    thresholds: Iterable[int] = (0, 2, 4, 6, 8, 10, 12),
    logger: Optional[logging.Logger] = None,
) -> Tuple[pd.DataFrame, Dict[int, List[List[int]]]]:
    """Sweep Hamming thresholds and report cluster/leakage statistics per threshold.

    Parameters
    ----------
    phash_values : list of int
        64-bit pHash values (one per image), aligned with `dataset_names`.
    dataset_names : list of str
        Source corpus identifier per image.
    md5_hashes : list of str, optional
        If provided, enables a "pHash-only" cross-corpus column that excludes
        clusters whose every member is also part of an MD5-exact group, so the
        reader can isolate the marginal contribution of perceptual hashing
        beyond byte-level duplication.
    thresholds : iterable of int
        Hamming thresholds to sweep. 0 = exact pHash match.

    Returns
    -------
    summary_df : pandas.DataFrame
        One row per threshold with cluster/image counts and retention.
    clusters_by_threshold : dict[int, list[list[int]]]
        Index-level cluster membership per threshold, for downstream sampling
        (e.g. ground-truth review).
    """
    n = len(phash_values)
    if len(dataset_names) != n:
        raise ValueError("phash_values and dataset_names must have equal length")
    if md5_hashes is not None and len(md5_hashes) != n:
        raise ValueError("md5_hashes must align with phash_values when provided")

    md5_dup_indices: set = set()
    if md5_hashes is not None:
        md5_groups: Dict[str, List[int]] = {}
        for idx, h in enumerate(md5_hashes):
            if h:
                md5_groups.setdefault(h, []).append(idx)
        for vals in md5_groups.values():
            if len(vals) > 1:
                md5_dup_indices.update(vals)

    rows: List[Dict[str, float]] = []
    clusters_by_threshold: Dict[int, List[List[int]]] = {}

    for t in sorted(set(int(x) for x in thresholds)):
        if logger:
            logger.info("sensitivity_sweep: threshold=%d (n=%d)", t, n)
        clusters = _clusters_at_threshold(phash_values, t)
        clusters_by_threshold[t] = clusters

        cluster_images: set = set()
        cross_clusters = 0
        cross_images = 0
        phash_only_cross_images = 0
        for cl in clusters:
            cluster_images.update(cl)
            sources = {dataset_names[i] for i in cl}
            if len(sources) > 1:
                cross_clusters += 1
                cross_images += len(cl)
                if md5_hashes is not None:
                    if not all(i in md5_dup_indices for i in cl):
                        phash_only_cross_images += len(cl)

        kept = n - len(cluster_images) + len(clusters)
        retention_pct = 100.0 * kept / n if n else 0.0

        rows.append(
            {
                "threshold": t,
                "n_clusters": len(clusters),
                "n_images_in_clusters": len(cluster_images),
                "pct_images_in_clusters": round(100.0 * len(cluster_images) / n, 2) if n else 0.0,
                "n_cross_corpus_clusters": cross_clusters,
                "n_cross_corpus_images": cross_images,
                "n_phash_only_cross_corpus_images": phash_only_cross_images,
                "retention_n": kept,
                "retention_pct": round(retention_pct, 2),
            }
        )

    return pd.DataFrame(rows), clusters_by_threshold
