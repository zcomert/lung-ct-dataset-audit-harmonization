"""Run a single QC pass for a dataset and create qc_manifest.csv."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from datetime import datetime
from functools import partial
from multiprocessing import Pool
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

from qc_core.config import QCPassConfig
from qc_core.config import DuplicateConfig, EmbeddingConfig
from qc_core.io import (
    discover_images,
    extract_label_components,
    extract_split_and_label,
    map_canonical_label,
    sample_items,
)
from run_report import generate_report
from qc_core.metrics import (
    calculate_blockiness,
    calculate_content_metrics,
    calculate_frequency_metrics,
    calculate_intensity_metrics,
    calculate_noise_metrics,
    calculate_sharpness_metrics,
)
from qc_core.utils import safe_gray


@dataclass(frozen=True)
class ProcessingConfig:
    min_dim: int
    max_dim: int
    max_aspect: float
    skip_frequency: bool
    skip_blockiness: bool


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run QC pass for a single dataset.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--dataset-root", type=str, required=True, help="Dataset root folder")
    parser.add_argument("--output-dir", type=str, default=None, help="Output directory")
    parser.add_argument("--num-workers", type=int, default=1, help="Worker count")
    parser.add_argument("--min-dim", type=int, default=64, help="Minimum dimension")
    parser.add_argument("--max-dim", type=int, default=4096, help="Maximum dimension")
    parser.add_argument("--max-aspect", type=float, default=4.0, help="Maximum aspect ratio")
    parser.add_argument("--skip-frequency", action="store_true", help="Skip FFT frequency metric")
    parser.add_argument("--skip-blockiness", action="store_true", help="Skip JPEG blockiness")
    parser.add_argument("--smoke-test", action="store_true", help="Run smoke test")
    parser.add_argument("--smoke-count", type=int, default=10, help="Smoke test sample count")
    parser.add_argument("--smoke-seed", type=int, default=42, help="Smoke test seed")
    parser.add_argument(
        "--generate-report",
        action="store_true",
        help="Also generate full report under the output directory.",
    )
    parser.add_argument("--report-bins", type=int, default=256, help="Report histogram bins")
    parser.add_argument(
        "--report-sample-images-per-dataset",
        type=int,
        default=None,
        help="Report histogram sampling per dataset",
    )
    parser.add_argument("--report-num-workers", type=int, default=1, help="Report histogram workers")
    parser.add_argument("--report-seed", type=int, default=42, help="Report seed")
    parser.add_argument(
        "--report-montage-per-label",
        type=int,
        default=6,
        help="Report montage images per label",
    )
    parser.add_argument(
        "--report-montage-max-labels",
        type=int,
        default=4,
        help="Report montage max label rows",
    )
    parser.add_argument(
        "--report-hist-max-images",
        type=int,
        default=200,
        help="Report histogram max images",
    )
    parser.add_argument(
        "--report-coverage-max-examples",
        type=int,
        default=12,
        help="Report coverage examples max",
    )
    parser.add_argument(
        "--report-embed-max-samples",
        type=int,
        default=2000,
        help="Report embedding max samples",
    )
    parser.add_argument(
        "--report-figure-3-mode",
        type=str,
        default="split",
        choices=["split", "combined", "both"],
        help="Report Figure 3 output mode",
    )
    return parser.parse_args()


def _process_single_image(
    img_path: Path, root_path: Path, config: ProcessingConfig
) -> Dict[str, Any]:
    record: Dict[str, Any] = {
        "file_path": str(img_path.relative_to(root_path).as_posix()),
        "dataset_name": root_path.name,
        "split": None,
        "raw_label": None,
        "canonical_label": None,
        "histology": None,
        "laterality": None,
        "lobe": None,
        "location": None,
        "t_stage": None,
        "n_stage": None,
        "m_stage": None,
        "stage_group": None,
        "file_ext": img_path.suffix.lower().lstrip("."),
        "file_size_bytes": None,
        "modified_time_utc": None,
        "height": None,
        "width": None,
        "num_channels": None,
        "has_alpha": None,
        "dtype": None,
        "bit_depth": None,
        "CORRUPT_FILE": False,
        "ZERO_VARIANCE": None,
        "UNEXPECTED_CHANNELS": None,
        "EXTREME_DIMENSIONS": None,
        "PROCESSING_ERROR": None,
    }

    try:
        stat = img_path.stat()
        record["file_size_bytes"] = int(stat.st_size)
        if stat.st_size == 0:
            record["CORRUPT_FILE"] = True
            return record
        record["modified_time_utc"] = (
            datetime.utcfromtimestamp(stat.st_mtime).isoformat() + "Z"
        )

        split, raw_label = extract_split_and_label(img_path, root_path)
        record["split"] = split
        record["raw_label"] = raw_label
        record["canonical_label"] = map_canonical_label(raw_label)
        record.update(extract_label_components(raw_label))

        img = cv2.imread(str(img_path), cv2.IMREAD_UNCHANGED)
        if img is None:
            record["CORRUPT_FILE"] = True
            return record

        if img.ndim == 2:
            height, width = img.shape
            channels = 1
        elif img.ndim == 3:
            height, width, channels = img.shape
        else:
            record["CORRUPT_FILE"] = True
            record["PROCESSING_ERROR"] = f"Unexpected image ndim: {img.ndim}"
            return record

        record["height"] = int(height)
        record["width"] = int(width)

        if height == 0 or width == 0:
            record["CORRUPT_FILE"] = True
            record["PROCESSING_ERROR"] = "Image has zero dimension"
            return record

        record["num_channels"] = int(channels)
        record["has_alpha"] = bool(channels == 4)
        record["dtype"] = str(img.dtype)
        if np.issubdtype(img.dtype, np.integer):
            record["bit_depth"] = int(img.dtype.itemsize * 8)

        record["UNEXPECTED_CHANNELS"] = channels not in (1, 3, 4)
        min_dim_val = min(height, width)
        max_dim_val = max(height, width)
        aspect = max_dim_val / max(1, min_dim_val)
        record["EXTREME_DIMENSIONS"] = (
            min_dim_val < config.min_dim
            or max_dim_val > config.max_dim
            or aspect > config.max_aspect
        )

        img_gray = safe_gray(img)
        if img_gray.size == 0:
            record["CORRUPT_FILE"] = True
            record["PROCESSING_ERROR"] = "Failed to convert to grayscale"
            return record

        record["ZERO_VARIANCE"] = float(np.var(img_gray)) <= 1e-9

        error_str = ""
        if not record["ZERO_VARIANCE"]:
            try:
                record.update(calculate_intensity_metrics(img_gray))
            except Exception as exc:
                error_str += f"intensity_metrics_failed: {exc}; "
            try:
                record.update(calculate_sharpness_metrics(img_gray))
            except Exception as exc:
                error_str += f"sharpness_metrics_failed: {exc}; "
            if not config.skip_frequency:
                try:
                    record.update(calculate_frequency_metrics(img_gray))
                except Exception as exc:
                    error_str += f"frequency_metrics_failed: {exc}; "
            try:
                record.update(calculate_noise_metrics(img_gray))
            except Exception as exc:
                error_str += f"noise_metrics_failed: {exc}; "
            try:
                record.update(calculate_content_metrics(img_gray))
            except Exception as exc:
                error_str += f"coverage_metrics_failed: {exc}; "
            if not config.skip_blockiness:
                try:
                    record.update(calculate_blockiness(img_gray, record["file_ext"]))
                except Exception as exc:
                    error_str += f"blockiness_metrics_failed: {exc}; "

        if error_str:
            record["PROCESSING_ERROR"] = error_str.strip()

    except Exception as exc:
        record["PROCESSING_ERROR"] = f"Unhandled Exception: {exc}"

    return record


def _order_columns(df: pd.DataFrame) -> pd.DataFrame:
    groups = [
        ["file_path", "file_ext", "file_size_bytes", "modified_time_utc"],
        ["dataset_name", "split", "raw_label", "canonical_label"],
        [
            "histology",
            "laterality",
            "lobe",
            "location",
            "t_stage",
            "n_stage",
            "m_stage",
            "stage_group",
        ],
        [
            "CORRUPT_FILE",
            "ZERO_VARIANCE",
            "UNEXPECTED_CHANNELS",
            "EXTREME_DIMENSIONS",
            "PROCESSING_ERROR",
            "height",
            "width",
            "num_channels",
            "has_alpha",
            "dtype",
            "bit_depth",
        ],
    ]
    ordered: List[str] = []
    for group in groups:
        for col in group:
            if col in df.columns and col not in ordered:
                ordered.append(col)
    remaining = [c for c in df.columns if c not in ordered]
    return df[ordered + sorted(remaining)]


def _write_label_mapping(df: pd.DataFrame, output_dir: Path) -> None:
    mapping = (
        df.groupby(["raw_label", "canonical_label"])
        .size()
        .reset_index(name="count")
        .sort_values(["count", "raw_label"], ascending=[False, True])
    )
    mapping.to_csv(output_dir / "label_mapping.csv", index=False)


def _write_label_richness(df: pd.DataFrame, output_dir: Path) -> None:
    component_fields = [
        "histology",
        "laterality",
        "lobe",
        "location",
        "t_stage",
        "n_stage",
        "m_stage",
        "stage_group",
    ]
    rows = []
    for dataset_name, group in df.groupby("dataset_name", sort=True):
        row = {"dataset_name": dataset_name, "num_images": int(len(group))}
        for field in component_fields:
            present = group[field].notna() & (group[field] != "")
            row[f"{field}_present_pct"] = float(present.mean() * 100.0)
            row[f"{field}_unique_count"] = int(group.loc[present, field].nunique())
        rows.append(row)
    pd.DataFrame(rows).sort_values("dataset_name").to_csv(
        output_dir / "label_richness.csv", index=False
    )


def _write_class_distribution(df: pd.DataFrame, output_dir: Path) -> None:
    dist = (
        df.groupby(["dataset_name", "split", "canonical_label"])
        .size()
        .reset_index(name="count")
    )
    total = dist.groupby(["dataset_name", "split"])["count"].transform("sum")
    dist["percent"] = (dist["count"] / total) * 100.0
    dist.to_csv(output_dir / "class_distribution.csv", index=False)


def _write_qc_summary(df: pd.DataFrame, output_dir: Path) -> None:
    summary = {
        "dataset_name": df["dataset_name"].iloc[0] if not df.empty else None,
        "num_images": int(len(df)),
        "split_counts": df["split"].value_counts(dropna=False).to_dict(),
        "canonical_label_counts": df["canonical_label"].value_counts(dropna=False).to_dict(),
        "qc_flags": {},
        "dimension_stats": {},
        "channel_counts": df["num_channels"].value_counts(dropna=False).to_dict(),
    }

    for flag in ["CORRUPT_FILE", "ZERO_VARIANCE", "UNEXPECTED_CHANNELS", "EXTREME_DIMENSIONS"]:
        if flag in df.columns:
            summary["qc_flags"][flag] = int(df[flag].fillna(False).sum())

    if "PROCESSING_ERROR" in df.columns:
        summary["qc_flags"]["PROCESSING_ERROR"] = int(df["PROCESSING_ERROR"].notna().sum())

    for col in ["height", "width"]:
        if col in df.columns:
            values = df[col].dropna()
            if not values.empty:
                summary["dimension_stats"][f"{col}_min"] = int(values.min())
                summary["dimension_stats"][f"{col}_max"] = int(values.max())
                summary["dimension_stats"][f"{col}_median"] = float(values.median())

    with (output_dir / "qc_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)


def main() -> None:
    args = parse_args()
    if args.num_workers < 1:
        raise ValueError("--num-workers must be >= 1")
    if args.report_num_workers < 1:
        raise ValueError("--report-num-workers must be >= 1")
    if args.report_bins <= 0:
        raise ValueError("--report-bins must be a positive integer")
    if args.report_sample_images_per_dataset is not None and args.report_sample_images_per_dataset <= 0:
        raise ValueError("--report-sample-images-per-dataset must be positive")
    if args.min_dim <= 0 or args.max_dim <= 0:
        raise ValueError("--min-dim and --max-dim must be positive")
    if args.min_dim > args.max_dim:
        raise ValueError("--min-dim cannot be greater than --max-dim")
    if args.max_aspect <= 0:
        raise ValueError("--max-aspect must be positive")
    root_path = Path(args.dataset_root).expanduser()
    if not root_path.exists() or not root_path.is_dir():
        raise FileNotFoundError(f"Dataset root not found: {root_path}")

    output_dir = Path(args.output_dir) if args.output_dir else Path("outputs") / root_path.name
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "figures").mkdir(exist_ok=True)

    config = ProcessingConfig(
        min_dim=args.min_dim,
        max_dim=args.max_dim,
        max_aspect=args.max_aspect,
        skip_frequency=args.skip_frequency,
        skip_blockiness=args.skip_blockiness,
    )

    images = discover_images(root_path, QCPassConfig().image_extensions)
    if not images:
        raise RuntimeError(f"No images found under {root_path}")

    if args.smoke_test:
        images = sample_items(images, args.smoke_count, args.smoke_seed)

    processing_func = partial(_process_single_image, root_path=root_path, config=config)
    records: List[Dict[str, Any]] = []

    if args.num_workers > 1:
        with Pool(args.num_workers) as pool:
            for record in tqdm(
                pool.imap(processing_func, images),
                total=len(images),
                desc="Processing",
                unit="img",
            ):
                records.append(record)
    else:
        for img_path in tqdm(images, desc="Processing", unit="img"):
            records.append(processing_func(img_path))

    df = pd.DataFrame(records)
    df = _order_columns(df)

    df.to_csv(output_dir / "qc_manifest.csv", index=False)
    _write_label_mapping(df, output_dir)
    _write_label_richness(df, output_dir)
    _write_class_distribution(df, output_dir)
    _write_qc_summary(df, output_dir)

    if args.generate_report:
        datasets_root = root_path.parent
        embedding_config = EmbeddingConfig(seed=args.report_seed, stratify_cols=["dataset_name"])
        duplicate_config = DuplicateConfig()
        generate_report(
            inputs=[str(output_dir / "qc_manifest.csv")],
            datasets_root=datasets_root,
            out_dir=output_dir,
            seed=args.report_seed,
            bins=args.report_bins,
            sample_images_per_dataset=args.report_sample_images_per_dataset,
            num_workers=args.report_num_workers,
            embedding_config=embedding_config,
            duplicate_config=duplicate_config,
            logger=None,
            figure_root=root_path,
            montage_per_label=args.report_montage_per_label,
            montage_max_labels=args.report_montage_max_labels,
            hist_max_images=args.report_hist_max_images,
            coverage_max_examples=args.report_coverage_max_examples,
            embed_max_samples=args.report_embed_max_samples,
            figure_3_mode=args.report_figure_3_mode,
        )

    print(f"[done] QC manifest written to {output_dir}")


if __name__ == "__main__":
    main()
