"""Generate full QC report from one or more qc_manifest.csv files."""

from __future__ import annotations

import argparse
import json
import logging
import time
from multiprocessing import Pool
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd

from qc_core.config import DuplicateConfig, EmbeddingConfig
from qc_core.duplicates import find_duplicates
from qc_core.embeddings import get_embeddings
from qc_core.io import load_manifests
from qc_core.metadata import collect_metadata
from qc_core.reporting import write_excel_report
from qc_core.stats import compute_domain_shift_metrics, kruskal_dunn_effects, summary_stats
from qc_core.utils import safe_gray, to_uint8
from qc_core import visuals
import generate_figures as gf


METRICS_TABLE_5 = [
    "intensity_mean",
    "intensity_std",
    "intensity_p5",
    "intensity_p95",
    "shannon_entropy",
    "clip_rate_low",
    "clip_rate_high",
]

METRICS_TABLE_6 = [
    "laplacian_variance",
    "tenengrad_gradient",
    "edge_density",
    "high_freq_energy_ratio",
    "wavelet_noise_mad",
    "local_variance_median",
    "jpeg_blockiness",
]

METRICS_TABLE_7 = [
    "foreground_fraction",
    "center_energy_fraction",
    "outer_energy_fraction",
]

ALL_STATS_METRICS = sorted(set(METRICS_TABLE_5 + METRICS_TABLE_6 + METRICS_TABLE_7))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate full QC report from qc_manifest.csv files.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--inputs", nargs="+", required=True, help="qc_manifest.csv paths")
    parser.add_argument("--datasets-root", type=str, required=True, help="Datasets root directory")
    parser.add_argument("--out-dir", type=str, default="report", help="Output directory")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--bins", type=int, default=256, help="Histogram bin count")
    parser.add_argument("--sample-images-per-dataset", type=int, default=None, help="Histogram sampling")
    parser.add_argument("--num-workers", type=int, default=1, help="Histogram workers")
    parser.add_argument("--embedding-model", type=str, default="resnet50", help="Embedding model")
    parser.add_argument("--embedding-device", type=str, default="cpu", help="Embedding device")
    parser.add_argument("--embedding-cache", type=str, default="cache/embeddings", help="Embedding cache dir")
    parser.add_argument("--embedding-max-samples", type=int, default=2000, help="Max embeddings")
    parser.add_argument("--embedding-image-size", type=int, default=224, help="Embedding image size")
    parser.add_argument("--embedding-batch-size", type=int, default=32, help="Embedding batch size")
    parser.add_argument("--duplicate-hash-size", type=int, default=8, help="aHash size")
    parser.add_argument("--duplicate-phash-size", type=int, default=32, help="pHash size")
    parser.add_argument("--duplicate-hamming", type=int, default=6, help="Hamming threshold")
    parser.add_argument("--montage-per-label", type=int, default=6, help="Montage images per label")
    parser.add_argument("--montage-max-labels", type=int, default=4, help="Montage max label rows")
    parser.add_argument("--hist-max-images", type=int, default=200, help="Histogram max images")
    parser.add_argument("--coverage-max-examples", type=int, default=12, help="Coverage examples max")
    parser.add_argument("--embed-max-samples", type=int, default=2000, help="Embedding max samples")
    parser.add_argument(
        "--figure-3-mode",
        type=str,
        default="split",
        choices=["split", "combined", "both"],
        help="Figure 3 output mode.",
    )
    parser.add_argument("--log-level", type=str, default="INFO", help="Log level")
    return parser.parse_args()


def configure_logger(level: str) -> logging.Logger:
    logger = logging.getLogger("run_report")
    logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter("[%(levelname)s] %(message)s")
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    return logger


def _ensure_full_paths(df: pd.DataFrame, datasets_root: Path) -> pd.DataFrame:
    if "full_path" in df.columns:
        return df
    df = df.copy()
    df["dataset_name"] = df["dataset_name"].astype(str)
    df["file_path"] = df["file_path"].astype(str)
    full_paths = []
    for dataset_name, rel_path in zip(df["dataset_name"], df["file_path"]):
        path = Path(rel_path)
        if path.is_absolute():
            full_paths.append(str(path))
        else:
            full_paths.append(str((datasets_root / dataset_name / path).resolve()))
    df["full_path"] = full_paths
    return df


def _sample_paths(
    df: pd.DataFrame, sample_images_per_dataset: Optional[int], seed: int
) -> pd.DataFrame:
    if not sample_images_per_dataset:
        return df
    rng = np.random.default_rng(seed)
    frames = []
    for dataset_name, group in df.groupby("dataset_name", sort=True):
        group_sorted = group.sort_values("full_path")
        if len(group_sorted) > sample_images_per_dataset:
            idx = rng.choice(len(group_sorted), size=sample_images_per_dataset, replace=False)
            idx = np.sort(idx)
            frames.append(group_sorted.iloc[idx])
        else:
            frames.append(group_sorted)
    return pd.concat(frames, ignore_index=True)


def _image_histogram_task(args: Tuple[str, str, int]) -> Tuple[str, Optional[np.ndarray], bool]:
    dataset_name, full_path, bins = args
    img = cv2.imread(full_path, cv2.IMREAD_UNCHANGED)
    if img is None:
        return dataset_name, None, False
    img_gray = safe_gray(img)
    if img_gray.size == 0:
        return dataset_name, None, False
    img_8u = to_uint8(img_gray)
    hist, _ = np.histogram(img_8u, bins=bins, range=(0, 256))
    return dataset_name, hist.astype(np.float64), True


def accumulate_histograms(
    df: pd.DataFrame,
    bins: int,
    num_workers: int,
    sample_images_per_dataset: Optional[int],
    seed: int,
) -> Dict[str, np.ndarray]:
    df_sampled = _sample_paths(df, sample_images_per_dataset, seed)
    histograms: Dict[str, np.ndarray] = {
        name: np.zeros(bins, dtype=np.float64) for name in sorted(df_sampled["dataset_name"].unique())
    }
    tasks = [
        (row.dataset_name, row.full_path, bins)
        for row in df_sampled.itertuples(index=False)
    ]

    if num_workers > 1:
        with Pool(num_workers) as pool:
            for dataset_name, hist, ok in pool.imap(_image_histogram_task, tasks):
                if not ok or hist is None:
                    continue
                histograms[dataset_name] += hist
    else:
        for task in tasks:
            dataset_name, hist, ok = _image_histogram_task(task)
            if not ok or hist is None:
                continue
            histograms[dataset_name] += hist

    return histograms


def build_table_1(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    label_col = "canonical_label" if "canonical_label" in df.columns else "raw_label"
    for dataset_name, group in df.groupby("dataset_name", sort=True):
        split_counts = group.get("split").value_counts(dropna=False).to_dict() if "split" in group.columns else {}
        class_counts = group[label_col].value_counts(dropna=False)
        num_classes = int(class_counts.shape[0])
        formats = sorted(group.get("file_ext", pd.Series(dtype=str)).dropna().unique().tolist())
        rows.append(
            {
                "dataset_name": dataset_name,
                "num_images": int(len(group)),
                "splits": json.dumps(split_counts, ensure_ascii=True),
                "num_classes": num_classes,
                "label_type": label_col,
                "file_exts": ",".join(formats),
            }
        )
    return pd.DataFrame(rows)


def build_table_2(df: pd.DataFrame) -> pd.DataFrame:
    label_col = "canonical_label" if "canonical_label" in df.columns else "raw_label"
    rows = []
    for dataset_name, group in df.groupby("dataset_name", sort=True):
        counts = group[label_col].value_counts(dropna=False)
        total = counts.sum()
        probs = (counts / total).values.astype(float)
        entropy = float(-np.sum(probs * np.log2(probs + 1e-12))) if total > 0 else 0.0
        max_min_ratio = float(counts.max() / max(1, counts.min())) if not counts.empty else 0.0
        for label, count in counts.items():
            rows.append(
                {
                    "dataset_name": dataset_name,
                    "label": str(label),
                    "count": int(count),
                    "percent": float(count / total * 100.0) if total > 0 else 0.0,
                    "entropy": entropy,
                    "max_min_ratio": max_min_ratio,
                }
            )
    return pd.DataFrame(rows)


def build_table_3(df: pd.DataFrame) -> pd.DataFrame:
    cols = [
        "raw_label",
        "canonical_label",
        "histology",
        "laterality",
        "lobe",
        "location",
        "t_stage",
        "n_stage",
        "m_stage",
        "stage_group",
    ]
    available = [c for c in cols if c in df.columns]
    if not available:
        return pd.DataFrame(columns=cols)
    return df[available].drop_duplicates().sort_values(available)


def build_table_4(df: pd.DataFrame) -> pd.DataFrame:
    flags = ["CORRUPT_FILE", "ZERO_VARIANCE", "UNEXPECTED_CHANNELS", "EXTREME_DIMENSIONS"]
    rows = []
    for dataset_name, group in df.groupby("dataset_name", sort=True):
        row = {"dataset_name": dataset_name, "num_images": int(len(group))}
        for flag in flags:
            if flag in group.columns:
                count = int(group[flag].fillna(False).sum())
                row[f"{flag}_count"] = count
                row[f"{flag}_pct"] = float(count / max(1, len(group)) * 100.0)
        rows.append(row)
    return pd.DataFrame(rows)


def _generate_figures_single_dataset(
    df: pd.DataFrame,
    root_path: Path,
    figures_dir: Path,
    seed: int,
    montage_per_label: int,
    montage_max_labels: int,
    hist_max_images: int,
    coverage_max_examples: int,
    embed_max_samples: int,
    figure_3_mode: str,
) -> None:
    figures_dir.mkdir(parents=True, exist_ok=True)

    gf.build_montage(
        df,
        root_path,
        figures_dir / "Figure_1_montage.png",
        per_label=montage_per_label,
        max_labels=montage_max_labels,
        seed=seed,
    )
    gf.build_intensity_histograms(
        df,
        root_path,
        figures_dir / "Figure_2_intensity_histograms.png",
        max_images=hist_max_images,
        seed=seed,
    )
    if figure_3_mode in {"combined", "both"}:
        gf.build_sharpness_noise_distributions(
            df,
            figures_dir / "Figure_3_sharpness_noise.png",
        )
    if figure_3_mode in {"split", "both"}:
        gf.build_sharpness_noise_distributions_split(
            df,
            figures_dir,
            filename_prefix="Figure_3_sharpness_noise",
        )
    gf.build_blockiness_clipping(
        df,
        figures_dir / "Figure_4_blockiness_clipping.png",
    )
    gf.build_coverage_examples(
        df,
        root_path,
        figures_dir / "Figure_5_coverage_examples.png",
        max_examples=coverage_max_examples,
    )
    gf.build_domain_shift_heatmap(
        df,
        figures_dir / "Figure_6_domain_shift.png",
    )
    gf.build_embedding_visualization(
        df,
        figures_dir / "Figure_7_embedding.png",
        max_samples=embed_max_samples,
        seed=seed,
    )


def generate_report(
    inputs: List[str],
    datasets_root: Path,
    out_dir: Path,
    seed: int,
    bins: int,
    sample_images_per_dataset: Optional[int],
    num_workers: int,
    embedding_config: EmbeddingConfig,
    duplicate_config: DuplicateConfig,
    logger: Optional[logging.Logger] = None,
    figure_root: Optional[Path] = None,
    montage_per_label: int = 6,
    montage_max_labels: int = 4,
    hist_max_images: int = 200,
    coverage_max_examples: int = 12,
    embed_max_samples: int = 2000,
    figure_3_mode: str = "split",
) -> None:
    if logger is None:
        logger = configure_logger("INFO")
    start_time = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    figures_dir = out_dir / "figures"
    figures_dir.mkdir(exist_ok=True)

    df = load_manifests(inputs, logger)
    if "dataset_name" not in df.columns or "file_path" not in df.columns:
        raise ValueError("Manifest must include dataset_name and file_path")

    df = _ensure_full_paths(df, datasets_root)

    table_1 = build_table_1(df)
    table_2 = build_table_2(df)
    table_3 = build_table_3(df)
    table_4 = build_table_4(df)
    table_5 = summary_stats(df, METRICS_TABLE_5)
    table_6 = summary_stats(df, METRICS_TABLE_6)
    table_7 = summary_stats(df, METRICS_TABLE_7)

    table_8, duplicate_details = find_duplicates(df, datasets_root, duplicate_config, logger)

    embeddings, embed_labels, embed_meta = get_embeddings(
        df,
        datasets_root,
        embedding_config,
        logger,
    )
    table_9 = compute_domain_shift_metrics(embeddings, embed_labels, seed=seed)

    table_10 = kruskal_dunn_effects(df, ALL_STATS_METRICS, logger=logger)

    dataset_names = sorted(df["dataset_name"].unique().tolist())
    if len(dataset_names) < 2:
        if table_9.empty:
            table_9 = pd.DataFrame(
                [
                    {
                        "dataset_a": dataset_names[0] if dataset_names else "N/A",
                        "dataset_b": "N/A",
                        "mmd": None,
                        "centroid_distance": None,
                        "frechet_distance": None,
                        "domain_auc": None,
                    }
                ]
            )
        if table_10.empty:
            table_10 = pd.DataFrame(
                [
                    {
                        "metric": "N/A",
                        "test": "insufficient_datasets",
                        "group_a": dataset_names[0] if dataset_names else "N/A",
                        "group_b": None,
                        "statistic": None,
                        "p_value": None,
                        "p_adjust": None,
                        "cliff_delta": None,
                    }
                ]
            )

    tables = {
        "Table_1_dataset_card": table_1,
        "Table_2_class_distribution": table_2,
        "Table_3_label_taxonomy": table_3,
        "Table_4_integrity": table_4,
        "Table_5_intensity_summary": table_5,
        "Table_6_sharpness_noise": table_6,
        "Table_7_coverage": table_7,
        "Table_8_duplicates": table_8,
        "Table_9_domain_shift": table_9,
        "Table_10_stats_effects": table_10,
    }

    excel_path = write_excel_report(tables, out_dir / "dataset_characterization.xlsx")

    histograms = accumulate_histograms(
        df,
        bins=bins,
        num_workers=num_workers,
        sample_images_per_dataset=sample_images_per_dataset,
        seed=seed,
    )

    if figure_root is not None:
        _generate_figures_single_dataset(
            df,
            figure_root,
            figures_dir,
            seed=seed,
            montage_per_label=montage_per_label,
            montage_max_labels=montage_max_labels,
            hist_max_images=hist_max_images,
            coverage_max_examples=coverage_max_examples,
            embed_max_samples=embed_max_samples,
            figure_3_mode=figure_3_mode,
        )
    else:
        fig1 = visuals.figure_1_montage(df, datasets_root, seed=seed)
        visuals.save_figure(fig1, figures_dir / "Figure_1_montage.png", dpi=200)

        fig2 = visuals.figure_2_intensity_histograms(histograms)
        visuals.save_figure(fig2, figures_dir / "Figure_2_intensity_histograms.png", dpi=300)

        fig3 = visuals.figure_3_sharpness_noise(df)
        visuals.save_figure(fig3, figures_dir / "Figure_3_sharpness_noise.png", dpi=300)

        fig4 = visuals.figure_4_blockiness_clipping(df)
        visuals.save_figure(fig4, figures_dir / "Figure_4_blockiness_clipping.png", dpi=300)

        fig5 = visuals.figure_5_coverage_examples(df, datasets_root)
        visuals.save_figure(fig5, figures_dir / "Figure_5_coverage_examples.png", dpi=300)

        fig6 = visuals.figure_6_domain_shift_heatmap(table_9)
        visuals.save_figure(fig6, figures_dir / "Figure_6_domain_shift.png", dpi=300)

        fig7 = visuals.figure_7_embedding_scatter(embeddings, embed_labels)
        visuals.save_figure(fig7, figures_dir / "Figure_7_embedding.png", dpi=300)

    if figure_root is None:
        for dataset_name in sorted(df["dataset_name"].unique()):
            dataset_dir = Path("outputs") / dataset_name / "figures"
            dataset_dir.mkdir(parents=True, exist_ok=True)
            subset = df[df["dataset_name"] == dataset_name]
            fig1_ds = visuals.figure_1_montage(subset, datasets_root, seed=seed)
            visuals.save_figure(fig1_ds, dataset_dir / "Figure_1_montage.png", dpi=200)
            fig5_ds = visuals.figure_5_coverage_examples(subset, datasets_root)
            visuals.save_figure(fig5_ds, dataset_dir / "Figure_5_coverage_examples.png", dpi=300)

    duplicate_details.to_csv(out_dir / "duplicate_details.csv", index=False)
    embed_meta.to_csv(out_dir / "embedding_samples.csv", index=False)

    end_time = time.time()
    metadata = collect_metadata(
        params={
            "inputs": inputs,
            "datasets_root": str(datasets_root),
            "bins": bins,
            "sample_images_per_dataset": sample_images_per_dataset,
            "num_workers": num_workers,
            "seed": seed,
            "embedding_model": embedding_config.model_name,
            "embedding_device": embedding_config.device,
            "embedding_cache": embedding_config.cache_dir,
            "embedding_max_samples": embedding_config.max_samples,
            "embedding_image_size": embedding_config.image_size,
            "embedding_batch_size": embedding_config.batch_size,
        },
        outputs={
            "excel": str(excel_path),
            "figures_dir": str(figures_dir),
            "duplicate_details": str(out_dir / "duplicate_details.csv"),
            "embedding_samples": str(out_dir / "embedding_samples.csv"),
        },
        start_time=start_time,
        end_time=end_time,
    )

    with (out_dir / "run_metadata.json").open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2)

    logger.info("Report written to %s", out_dir)


def main() -> None:
    args = parse_args()
    logger = configure_logger(args.log_level)
    if args.bins <= 0:
        raise ValueError("--bins must be a positive integer")
    if args.num_workers < 1:
        raise ValueError("--num-workers must be >= 1")
    if args.sample_images_per_dataset is not None and args.sample_images_per_dataset <= 0:
        raise ValueError("--sample-images-per-dataset must be positive")

    datasets_root = Path(args.datasets_root).expanduser()
    if not datasets_root.exists() or not datasets_root.is_dir():
        raise FileNotFoundError(f"datasets_root not found: {datasets_root}")

    duplicate_config = DuplicateConfig(
        hash_size=args.duplicate_hash_size,
        phash_size=args.duplicate_phash_size,
        hamming_threshold=args.duplicate_hamming,
    )
    embedding_config = EmbeddingConfig(
        model_name=args.embedding_model,
        batch_size=args.embedding_batch_size,
        device=args.embedding_device,
        cache_dir=args.embedding_cache,
        max_samples=args.embedding_max_samples,
        image_size=args.embedding_image_size,
        seed=args.seed,
        stratify_cols=["dataset_name"],
    )
    generate_report(
        inputs=args.inputs,
        datasets_root=datasets_root,
        out_dir=Path(args.out_dir),
        seed=args.seed,
        bins=args.bins,
        sample_images_per_dataset=args.sample_images_per_dataset,
        num_workers=args.num_workers,
        embedding_config=embedding_config,
        duplicate_config=duplicate_config,
        logger=logger,
        montage_per_label=args.montage_per_label,
        montage_max_labels=args.montage_max_labels,
        hist_max_images=args.hist_max_images,
        coverage_max_examples=args.coverage_max_examples,
        embed_max_samples=args.embed_max_samples,
        figure_3_mode=args.figure_3_mode,
    )


if __name__ == "__main__":
    main()
