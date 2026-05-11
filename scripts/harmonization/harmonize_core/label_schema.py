"""Label schema definitions and application for harmonization pipeline."""

from __future__ import annotations

import logging
from typing import List, Optional, Tuple

import pandas as pd

SCHEMA_A_LABELS = frozenset({"LUAD", "LUSC", "LCLC", "Normal"})
SCHEMA_B_LABELS = frozenset({"LUAD", "LUSC", "LCLC", "Malignant", "Normal"})


def apply_schema(
    df: pd.DataFrame, schema: str, logger: Optional[logging.Logger] = None
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Apply label schema and return (kept_df, excluded_df).

    Schema A: 4-class histology (LUAD, LUSC, LCLC, Normal)
    Schema B: 2-class binary malignancy (Malignant, Normal)
    """
    if schema == "A":
        return _apply_schema_a(df, logger)
    elif schema == "B":
        return _apply_schema_b(df, logger)
    else:
        raise ValueError(f"Unknown schema: {schema}")


def _apply_schema_a(df: pd.DataFrame, logger: Optional[logging.Logger] = None) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Apply Schema A: keep rows in SCHEMA_A_LABELS."""
    mask = df["canonical_label"].isin(SCHEMA_A_LABELS)
    kept = df[mask].copy()
    excluded = df[~mask].copy()

    kept["harmonized_label"] = kept["canonical_label"]
    excluded["exclusion_reason"] = "schema_mismatch"

    if logger:
        logger.info("Schema A applied: kept %d rows, excluded %d rows", len(kept), len(excluded))

    return kept, excluded


def _apply_schema_b(df: pd.DataFrame, logger: Optional[logging.Logger] = None) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Apply Schema B: keep rows in SCHEMA_B_LABELS, map to binary."""
    mask = df["canonical_label"].isin(SCHEMA_B_LABELS)
    kept = df[mask].copy()
    excluded = df[~mask].copy()

    kept["harmonized_label"] = kept["canonical_label"].apply(
        lambda x: "Normal" if x == "Normal" else "Malignant"
    )
    excluded["exclusion_reason"] = "schema_mismatch"

    if logger:
        logger.info("Schema B applied: kept %d rows, excluded %d rows", len(kept), len(excluded))

    return kept, excluded


def get_schema_classes(schema: str) -> List[str]:
    """Return list of class names for the given schema."""
    if schema == "A":
        return ["LUAD", "LUSC", "LCLC", "Normal"]
    elif schema == "B":
        return ["Malignant", "Normal"]
    else:
        raise ValueError(f"Unknown schema: {schema}")
