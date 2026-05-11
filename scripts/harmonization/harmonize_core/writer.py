"""Write processed images and metadata to the output directory structure."""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import pandas as pd

from . import image_ops
from .config import HarmonizeConfig


def canonical_filename(dataset: str, orig_stem: str, filepath: str) -> str:
    """
    Build canonical filename: <dataset>_<orig_stem>_<hash8>.png

    hash8 = first 8 chars of md5(filepath.encode())
    """
    hash8 = hashlib.md5(filepath.encode()).hexdigest()[:8]
    return f"{dataset}_{orig_stem}_{hash8}.png"


def write_image(
    src_filepath: str,
    out_dir: str,
    split: str,
    label: str,
    filename: str,
    config: HarmonizeConfig,
    reference_img: Optional[np.ndarray] = None,
    logger: Optional[logging.Logger] = None,
) -> Optional[str]:
    """
    Process src_filepath through image_ops.process_image() and save as PNG.

    Args:
        src_filepath: Path to source image.
        out_dir: Output directory root.
        split: 'train', 'valid', or 'test'.
        label: Harmonized class name (e.g. 'LUAD').
        filename: Canonical filename (from canonical_filename()).
        config: HarmonizeConfig object.
        reference_img: Optional reference image for histogram matching (preprocessed).
        logger: Optional logger instance.

    Returns:
        Output path string, or None on failure (logs error).
    """
    try:
        processed_img = image_ops.process_image(
            src_filepath,
            target_size=config.target_size,
            use_clahe=config.apply_clahe,
            clip_limit=config.clahe_clip_limit,
            tile_size=config.clahe_tile_size,
            pad_value=config.pad_value,
            reference_hist=reference_img,
        )
    except Exception as e:
        if logger:
            logger.error(f"Failed to process image {src_filepath}: {e}")
        return None

    out_path = Path(out_dir) / split / label / filename
    out_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        success = cv2.imwrite(str(out_path), processed_img)
        if not success:
            if logger:
                logger.error(f"Failed to write image to {out_path}")
            return None
    except Exception as e:
        if logger:
            logger.error(f"Exception writing image to {out_path}: {e}")
        return None

    return str(out_path)


def write_manifest(df: pd.DataFrame, out_dir: str) -> None:
    """Write harmonized_manifest.csv to out_dir."""
    out_path = Path(out_dir) / "harmonized_manifest.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)


def write_exclusions(
    excluded_schema: pd.DataFrame,
    excluded_dedup: pd.DataFrame,
    out_dir: str,
) -> None:
    """Write excluded_due_to_schema.csv and excluded_due_to_duplication.csv."""
    out_dir_path = Path(out_dir)
    out_dir_path.mkdir(parents=True, exist_ok=True)

    if not excluded_schema.empty:
        schema_path = out_dir_path / "excluded_due_to_schema.csv"
        excluded_schema.to_csv(schema_path, index=False)

    if not excluded_dedup.empty:
        dedup_path = out_dir_path / "excluded_due_to_duplication.csv"
        excluded_dedup.to_csv(dedup_path, index=False)


def write_summary(summary: dict, out_dir: str) -> None:
    """Write harmonization_summary.json to out_dir."""
    out_path = Path(out_dir) / "harmonization_summary.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)


def write_class_distribution(df: pd.DataFrame, out_dir: str) -> None:
    """
    Write class_distribution_harmonized.csv: rows=split, cols=class, values=count.
    """
    dist = pd.crosstab(df["assigned_split"], df["harmonized_label"])
    out_path = Path(out_dir) / "class_distribution_harmonized.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    dist.to_csv(out_path)
