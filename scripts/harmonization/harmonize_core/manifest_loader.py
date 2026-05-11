"""Manifest loading and merging for harmonization pipeline."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import List, Optional

import pandas as pd


def load_manifests(manifest_paths: List[str], logger: Optional[logging.Logger] = None) -> pd.DataFrame:
    """Load and concatenate qc_manifest.csv files.

    Infers dataset name from path if 'dataset' column is missing.
    For path like 'outputs/chest-ct-scan/qc_manifest.csv', infers 'chest-ct-scan'.
    """
    frames = []
    for path_str in manifest_paths:
        path = Path(path_str)
        if not path.exists():
            raise FileNotFoundError(f"Manifest not found: {path}")

        df = pd.read_csv(path)

        if "dataset_name" not in df.columns:
            inferred = path.parent.name
            df["dataset_name"] = inferred

        frames.append(df)
        if logger:
            ds = df["dataset_name"].iloc[0] if len(df) > 0 else "unknown"
            logger.info("Loaded %d rows from %s", len(df), ds)

    if not frames:
        raise ValueError("No manifest paths provided.")

    combined = pd.concat(frames, ignore_index=True)

    if logger:
        logger.info("Combined %d rows from %d manifest(s)", len(combined), len(frames))
        if "dataset_name" in combined.columns:
            for ds, count in combined.groupby("dataset_name").size().items():
                logger.info("  %s: %d rows", ds, count)

    return combined


def validate_manifest_columns(df: pd.DataFrame, required: List[str]) -> None:
    """Raise ValueError if any required column is missing."""
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")


def load_duplicates(duplicates_path: str, logger: Optional[logging.Logger] = None) -> pd.DataFrame:
    """Load duplicate_details.csv.

    Returns empty DataFrame with schema columns if file doesn't exist.
    Logs cluster counts by method if file is loaded.
    """
    path = Path(duplicates_path)
    schema_cols = ["method", "cluster_id", "filepath", "dataset"]

    if not path.exists():
        if logger:
            logger.info("Duplicates file not found: %s", path)
        return pd.DataFrame(columns=schema_cols)

    df = pd.read_csv(path)

    if logger:
        logger.info("Loaded %d duplicate entries", len(df))
        if "method" in df.columns:
            for method, count in df.groupby("method").size().items():
                logger.info("  %s: %d entries", method, count)

    return df
