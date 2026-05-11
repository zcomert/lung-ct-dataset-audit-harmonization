"""pHash Hamming threshold sensitivity, ground-truth sampling, and CT negative control.

Outputs (under --out-dir, default report/sensitivity/):
  - phash_md5_cache.csv            per-image MD5 + pHash cache (re-used across runs)
  - sensitivity_sweep.csv          one row per Hamming threshold
  - sensitivity_sweep.png          threshold vs cluster count and retention
  - ground_truth_sample.csv        50 pHash-only cross-corpus pairs to be scored
  - ground_truth/<id>.png          side-by-side montage per sampled pair
  - ct_negative_control.csv        200 different-image Normal pairs with distance
  - ct_negative_control.png        distance histogram with threshold=6 marker

Usage:
    conda run -n image-processing python run_phash_sensitivity.py
"""

from __future__ import annotations

import argparse
import logging
import random
import sys
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from qc_core.duplicates import (
    compute_md5,
    hamming_distance,
    phash,
    sensitivity_sweep,
    _clusters_at_threshold,
)
from qc_core.utils import safe_gray


DATASETS = ["chest-ct-scan", "iq-othnccd", "kaggle-ct", "lung-cancer"]
DEFAULT_THRESHOLDS = [0, 2, 4, 6, 8, 10, 12]


def setup_logger() -> logging.Logger:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )
    return logging.getLogger("phash_sensitivity")


def load_manifests(repo_root: Path) -> pd.DataFrame:
    frames = []
    for ds in DATASETS:
        path = repo_root / "outputs" / ds / "qc_manifest.csv"
        if not path.exists():
            raise FileNotFoundError(f"Manifest not found: {path}")
        df = pd.read_csv(path, usecols=["file_path", "dataset_name", "split", "canonical_label"])
        frames.append(df)
    out = pd.concat(frames, ignore_index=True)
    out["dataset_name"] = out["dataset_name"].astype(str)
    out["file_path"] = out["file_path"].astype(str)
    out["split"] = out["split"].astype(str)
    return out


def compute_or_load_hashes(
    df: pd.DataFrame, datasets_root: Path, cache_path: Path, logger: logging.Logger
) -> pd.DataFrame:
    if cache_path.exists():
        cached = pd.read_csv(cache_path)
        if len(cached) == len(df) and (cached["file_path"].tolist() == df["file_path"].tolist()):
            logger.info("Loaded pHash/MD5 cache from %s (n=%d)", cache_path, len(cached))
            return cached
        logger.warning("Cache size/order mismatch — recomputing.")

    md5_vals: List[str] = []
    phash_vals: List[int] = []
    n = len(df)
    for i, (ds, rel) in enumerate(zip(df["dataset_name"], df["file_path"])):
        full = datasets_root / ds / rel
        if not full.exists():
            md5_vals.append("")
            phash_vals.append(0)
            continue
        try:
            md5_vals.append(compute_md5(full))
            img = cv2.imread(str(full), cv2.IMREAD_UNCHANGED)
            if img is None:
                phash_vals.append(0)
            else:
                phash_vals.append(phash(safe_gray(img), hash_size=32))
        except Exception as exc:  # noqa: BLE001
            logger.warning("Hash failed for %s: %s", full, exc)
            md5_vals.append("")
            phash_vals.append(0)
        if (i + 1) % 500 == 0:
            logger.info("hashed %d / %d", i + 1, n)

    out = df.copy()
    out["md5"] = md5_vals
    out["phash"] = phash_vals
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(cache_path, index=False)
    logger.info("Saved hash cache to %s", cache_path)
    return out


def plot_sweep(sweep_df: pd.DataFrame, out_png: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    ax = axes[0]
    ax.plot(sweep_df["threshold"], sweep_df["n_clusters"], marker="o", label="all clusters")
    ax.plot(
        sweep_df["threshold"],
        sweep_df["n_cross_corpus_clusters"],
        marker="s",
        label="cross-corpus clusters",
    )
    ax.axvline(6, color="red", linestyle="--", alpha=0.6, label="operating point (t=6)")
    ax.set_xlabel("Hamming threshold")
    ax.set_ylabel("pHash near-duplicate clusters")
    ax.set_title("Cluster count vs threshold")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)

    ax = axes[1]
    ax.plot(sweep_df["threshold"], sweep_df["retention_pct"], marker="o", color="green")
    ax.axvline(6, color="red", linestyle="--", alpha=0.6)
    ax.set_xlabel("Hamming threshold")
    ax.set_ylabel("Retention (% of audit universe)")
    ax.set_title("Hypothetical retention vs threshold")
    ax.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def sample_ground_truth_pairs(
    df: pd.DataFrame,
    threshold: int,
    n_pairs: int,
    seed: int,
    logger: logging.Logger,
) -> pd.DataFrame:
    """Sample pHash-only cross-corpus clusters at the operating threshold."""
    phash_vals = df["phash"].tolist()
    md5_vals = df["md5"].tolist()
    ds_names = df["dataset_name"].tolist()

    md5_dup_idx = set()
    md5_groups: dict = {}
    for i, h in enumerate(md5_vals):
        if h:
            md5_groups.setdefault(h, []).append(i)
    for vals in md5_groups.values():
        if len(vals) > 1:
            md5_dup_idx.update(vals)

    clusters = _clusters_at_threshold(phash_vals, threshold)
    eligible = []
    for cl in clusters:
        sources = {ds_names[i] for i in cl}
        if len(sources) < 2:
            continue
        if all(i in md5_dup_idx for i in cl):
            continue
        eligible.append(cl)
    logger.info("Eligible pHash-only cross-corpus clusters: %d", len(eligible))

    rng = random.Random(seed)
    if len(eligible) > n_pairs:
        eligible = rng.sample(eligible, n_pairs)

    rows = []
    for cid, cl in enumerate(eligible, start=1):
        anchor = cl[0]
        anchor_h = phash_vals[anchor]
        anchor_ds = ds_names[anchor]
        cross = [j for j in cl[1:] if ds_names[j] != anchor_ds]
        if not cross:
            for k in cl[1:]:
                others = [j for j in cl if ds_names[j] != ds_names[k]]
                if others:
                    anchor = k
                    anchor_h = phash_vals[anchor]
                    anchor_ds = ds_names[anchor]
                    cross = others
                    break
        farthest = max(cross, key=lambda j: hamming_distance(anchor_h, phash_vals[j]))
        rows.append(
            {
                "pair_id": f"gt_{cid:03d}",
                "cluster_size": len(cl),
                "hamming_distance": hamming_distance(anchor_h, phash_vals[farthest]),
                "anchor_dataset": ds_names[anchor],
                "anchor_path": df.iloc[anchor]["file_path"],
                "farthest_dataset": ds_names[farthest],
                "farthest_path": df.iloc[farthest]["file_path"],
                "verdict_rater1": "",
                "verdict_rater2": "",
            }
        )
    return pd.DataFrame(rows)


def write_pair_montages(
    sample_df: pd.DataFrame, datasets_root: Path, out_dir: Path
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for _, row in sample_df.iterrows():
        a = datasets_root / row["anchor_dataset"] / row["anchor_path"]
        b = datasets_root / row["farthest_dataset"] / row["farthest_path"]
        if not a.exists() or not b.exists():
            continue
        ia = cv2.imread(str(a), cv2.IMREAD_UNCHANGED)
        ib = cv2.imread(str(b), cv2.IMREAD_UNCHANGED)
        if ia is None or ib is None:
            continue
        ga = safe_gray(ia)
        gb = safe_gray(ib)
        target = 256
        ga = cv2.resize(ga, (target, target), interpolation=cv2.INTER_AREA)
        gb = cv2.resize(gb, (target, target), interpolation=cv2.INTER_AREA)

        fig, ax = plt.subplots(1, 2, figsize=(6, 3.4))
        ax[0].imshow(ga, cmap="gray")
        ax[0].set_title(f"{row['anchor_dataset']}\n{Path(row['anchor_path']).name}", fontsize=8)
        ax[0].axis("off")
        ax[1].imshow(gb, cmap="gray")
        ax[1].set_title(f"{row['farthest_dataset']}\n{Path(row['farthest_path']).name}", fontsize=8)
        ax[1].axis("off")
        fig.suptitle(
            f"{row['pair_id']} | Hamming = {row['hamming_distance']} | cluster size = {row['cluster_size']}",
            fontsize=9,
        )
        fig.tight_layout()
        fig.savefig(out_dir / f"{row['pair_id']}.png", dpi=120)
        plt.close(fig)


def ct_negative_control(
    df: pd.DataFrame,
    n_pairs: int,
    seed: int,
    logger: logging.Logger,
    out_csv: Path,
    out_png: Path,
) -> None:
    """Random pairs of distinct IQ-OTH/NCCD Normal images.

    Patient identity is not exposed in the public IQ-OTH/NCCD release, so this
    serves as a same-corpus, same-class baseline rather than a strict
    different-patient control. The pHash distance distribution still characterises
    how often visually distinct Normal slices fall under the operating threshold.
    """
    iq = df[(df["dataset_name"] == "iq-othnccd") & (df["canonical_label"] == "Normal")]
    iq = iq.reset_index(drop=True)
    if len(iq) < 2:
        logger.warning("Not enough IQ-OTH Normal images for negative control.")
        return

    rng = random.Random(seed)
    pairs: List[Tuple[int, int]] = []
    seen: set = set()
    n = len(iq)
    while len(pairs) < n_pairs and len(seen) < n * (n - 1) // 2:
        i, j = rng.sample(range(n), 2)
        key = (min(i, j), max(i, j))
        if key in seen:
            continue
        seen.add(key)
        if iq.iloc[i]["file_path"] == iq.iloc[j]["file_path"]:
            continue
        pairs.append(key)

    rows = []
    for i, j in pairs:
        d = hamming_distance(int(iq.iloc[i]["phash"]), int(iq.iloc[j]["phash"]))
        rows.append(
            {
                "path_a": iq.iloc[i]["file_path"],
                "path_b": iq.iloc[j]["file_path"],
                "hamming_distance": d,
            }
        )
    out_df = pd.DataFrame(rows)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_csv, index=False)

    le6 = (out_df["hamming_distance"] <= 6).mean() * 100.0
    median = out_df["hamming_distance"].median()
    logger.info(
        "CT negative control: n=%d pairs, median Hamming=%.1f, %.2f%% <= 6",
        len(out_df),
        median,
        le6,
    )

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(out_df["hamming_distance"], bins=range(0, 65, 2), color="steelblue", edgecolor="black")
    ax.axvline(6, color="red", linestyle="--", label=f"t=6 ({le6:.1f}% below)")
    ax.set_xlabel("Hamming distance (IQ-OTH/NCCD Normal pairs)")
    ax.set_ylabel("Pair count")
    ax.set_title(f"Same-corpus same-class baseline (n={len(out_df)}, median={median:.0f})")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).parent)
    parser.add_argument("--datasets-root", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument(
        "--thresholds",
        type=int,
        nargs="+",
        default=DEFAULT_THRESHOLDS,
    )
    parser.add_argument("--operating-threshold", type=int, default=6)
    parser.add_argument("--gt-pairs", type=int, default=50)
    parser.add_argument("--neg-control-pairs", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-montages", action="store_true")
    args = parser.parse_args()

    repo_root = args.repo_root.resolve()
    datasets_root = (args.datasets_root or (repo_root / "datasets")).resolve()
    out_dir = (args.out_dir or (repo_root / "report" / "sensitivity")).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    logger = setup_logger()
    logger.info("repo_root=%s", repo_root)
    logger.info("datasets_root=%s", datasets_root)
    logger.info("out_dir=%s", out_dir)

    df = load_manifests(repo_root)
    logger.info("Loaded manifests: n=%d", len(df))

    cache_path = out_dir / "phash_md5_cache.csv"
    df = compute_or_load_hashes(df, datasets_root, cache_path, logger)

    sweep_df, _ = sensitivity_sweep(
        df["phash"].tolist(),
        df["dataset_name"].tolist(),
        md5_hashes=df["md5"].tolist(),
        thresholds=args.thresholds,
        logger=logger,
    )
    sweep_csv = out_dir / "sensitivity_sweep.csv"
    sweep_df.to_csv(sweep_csv, index=False)
    logger.info("Wrote sweep:\n%s", sweep_df.to_string(index=False))
    plot_sweep(sweep_df, out_dir / "sensitivity_sweep.png")

    sample_df = sample_ground_truth_pairs(
        df,
        threshold=args.operating_threshold,
        n_pairs=args.gt_pairs,
        seed=args.seed,
        logger=logger,
    )
    sample_df.to_csv(out_dir / "ground_truth_sample.csv", index=False)
    logger.info("Ground-truth sample: n=%d pairs", len(sample_df))
    if not args.skip_montages:
        write_pair_montages(sample_df, datasets_root, out_dir / "ground_truth")

    ct_negative_control(
        df,
        n_pairs=args.neg_control_pairs,
        seed=args.seed,
        logger=logger,
        out_csv=out_dir / "ct_negative_control.csv",
        out_png=out_dir / "ct_negative_control.png",
    )

    logger.info("Done.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
