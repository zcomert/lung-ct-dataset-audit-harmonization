"""Stratified train/valid/test split with pHash-aware group assignment."""

from __future__ import annotations

import logging
from typing import Optional

import pandas as pd
from sklearn.model_selection import train_test_split


def assign_splits(
    df: pd.DataFrame,
    duplicates_df: pd.DataFrame,
    ratios: tuple = (0.70, 0.15, 0.15),
    random_seed: int = 42,
    label_col: str = "harmonized_label",
    logger: Optional[logging.Logger] = None,
) -> pd.DataFrame:
    """
    Assign 'assigned_split' column ('train', 'valid', 'test') to each row.
    Uses stratified split on harmonized_label with pHash-group awareness.

    pHash neighbors stay in the same split (group-aware split).
    Rows sharing a pHash cluster get the same group ID; singletons get unique IDs.

    Args:
        df: Input DataFrame with at least 'filepath' and label_col columns.
        duplicates_df: DataFrame with pHash cluster info (columns: cluster_id, method, filepath).
        ratios: (train_ratio, valid_ratio, test_ratio). Must sum to 1.0.
        random_seed: Seed for deterministic splits.
        label_col: Column name for stratification (default 'harmonized_label').
        logger: Optional logger instance.

    Returns:
        DataFrame with new 'assigned_split' column ('train', 'valid', 'test').
    """
    result_df = df.copy()
    result_df["assigned_split"] = "train"

    if not all([label_col in result_df.columns]):
        if logger:
            logger.warning(f"Label column '{label_col}' not found in df; assigning all to 'train'")
        return result_df

    phash_groups = _build_phash_groups(result_df, duplicates_df)
    result_df["_phash_group_id"] = _row_keys(result_df).map(phash_groups)

    group_df = _create_group_level_df(result_df, phash_groups, label_col)

    train_groups, valid_groups, test_groups = _stratified_group_split(
        group_df, ratios, label_col, random_seed
    )

    group_to_split = {}
    for group_id in train_groups:
        group_to_split[group_id] = "train"
    for group_id in valid_groups:
        group_to_split[group_id] = "valid"
    for group_id in test_groups:
        group_to_split[group_id] = "test"

    result_df["assigned_split"] = result_df["_phash_group_id"].map(group_to_split)
    result_df = result_df.drop(columns=["_phash_group_id"])

    _log_split_summary(result_df, label_col, logger)

    return result_df


def _build_phash_groups(df: pd.DataFrame, duplicates_df: pd.DataFrame) -> dict:
    """
    Build a dict mapping filepath → phash_group_id.

    Rows with the same pHash cluster_id get the same group ID.
    Singletons (not in duplicates_df) get unique group IDs.
    """
    phash_groups = {}
    duplicates_dataset_col = _resolve_dataset_column(duplicates_df)
    manifest_keys = set(_row_keys(df))

    if duplicates_df.empty or "method" not in duplicates_df.columns:
        for idx, row in df.iterrows():
            phash_groups[_row_key(row)] = f"singleton_{idx}"
        return phash_groups

    phash_dup = duplicates_df[duplicates_df["method"] == "phash"]

    if phash_dup.empty:
        for idx, row in df.iterrows():
            phash_groups[_row_key(row)] = f"singleton_{idx}"
        return phash_groups

    phash_clusters = phash_dup.groupby("cluster_id")
    for cluster_id, cluster_rows in phash_clusters:
        group_id = f"phash_cluster_{cluster_id}"
        for _, row in cluster_rows.iterrows():
            row_key = _row_key(row, dataset_col=duplicates_dataset_col)
            if row_key in manifest_keys:
                phash_groups[row_key] = group_id

    seen = set(phash_groups.keys())
    for idx, row in df.iterrows():
        row_key = _row_key(row)
        if row_key not in seen:
            phash_groups[row_key] = f"singleton_{idx}"

    return phash_groups


def _create_group_level_df(
    df: pd.DataFrame, phash_groups: dict, label_col: str
) -> pd.DataFrame:
    """
    Create a group-level DataFrame with one row per unique phash_group_id.
    Label = majority label in the group.
    """
    df_with_groups = df.copy()
    df_with_groups["_phash_group_id"] = _row_keys(df_with_groups).map(phash_groups)

    group_level = df_with_groups.groupby("_phash_group_id").agg(
        {label_col: lambda x: x.mode()[0] if not x.mode().empty else x.iloc[0]}
    ).reset_index()

    return group_level


def _stratified_group_split(
    group_df: pd.DataFrame, ratios: tuple, label_col: str, random_seed: int
) -> tuple:
    """
    Stratified split at group level using sklearn.model_selection.train_test_split.

    Returns (train_group_ids, valid_group_ids, test_group_ids).
    """
    train_ratio, valid_ratio, test_ratio = ratios

    assert abs(train_ratio + valid_ratio + test_ratio - 1.0) < 1e-6, "Ratios must sum to 1.0"

    test_size = test_ratio
    temp_train_ratio = 1.0 - test_size
    valid_size = valid_ratio / temp_train_ratio if temp_train_ratio > 0 else 0

    temp_groups, test_groups = train_test_split(
        group_df["_phash_group_id"].values,
        test_size=test_size,
        stratify=_stratify_or_none(group_df[label_col], logger=None),
        random_state=random_seed,
    )

    if valid_size > 0:
        temp_df = group_df[group_df["_phash_group_id"].isin(temp_groups)].reset_index(drop=True)
        train_groups, valid_groups = train_test_split(
            temp_df["_phash_group_id"].values,
            test_size=valid_size,
            stratify=_stratify_or_none(temp_df[label_col], logger=None),
            random_state=random_seed,
        )
    else:
        train_groups = temp_groups
        valid_groups = []

    return set(train_groups), set(valid_groups), set(test_groups)


def _log_split_summary(df: pd.DataFrame, label_col: str, logger: Optional[logging.Logger] = None) -> None:
    """Log stratification balance across splits."""
    if logger is None:
        return

    split_summary = pd.crosstab(df["assigned_split"], df[label_col], margins=True)
    logger.info(f"\nStratified split distribution:\n{split_summary}")

    for split in ["train", "valid", "test"]:
        subset = df[df["assigned_split"] == split]
        if len(subset) > 0:
            logger.info(f"{split.upper()}: {len(subset)} images")


def _resolve_dataset_column(df: pd.DataFrame) -> str:
    """Return the dataset identifier column used by the dataframe."""
    if "dataset_name" in df.columns:
        return "dataset_name"
    if "dataset" in df.columns:
        return "dataset"
    return "dataset_name"


def _row_keys(df: pd.DataFrame, dataset_col: str = "dataset_name") -> pd.Series:
    """Build stable row keys using dataset + relative file path."""
    dataset_values = (
        df[dataset_col]
        if dataset_col in df.columns
        else pd.Series("", index=df.index, dtype="object")
    )
    return pd.Series(
        list(zip(dataset_values.fillna("").astype(str), df["file_path"].fillna("").astype(str))),
        index=df.index,
    )


def _row_key(row: pd.Series, dataset_col: str = "dataset_name") -> tuple[str, str]:
    """Build the row key for a single record."""
    return (str(row.get(dataset_col, "")), str(row["file_path"]))


def _stratify_or_none(labels: pd.Series, logger: Optional[logging.Logger] = None):
    """Fallback to unstratified splitting when class counts are too small."""
    counts = labels.value_counts()
    if counts.empty or counts.min() < 2:
        if logger:
            logger.warning("Insufficient group counts for stratified split; falling back to random split")
        return None
    return labels.values
