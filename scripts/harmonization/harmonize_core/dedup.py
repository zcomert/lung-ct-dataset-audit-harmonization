"""Deduplication policy for harmonization pipeline."""

from __future__ import annotations

import logging
from typing import Optional

import pandas as pd


def apply_dedup_policy(
    manifest_df: pd.DataFrame,
    duplicates_df: pd.DataFrame,
    logger: Optional[logging.Logger] = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Apply deduplication policy using MD5 and pHash clusters.

    Returns (kept_df, excluded_df).
    kept_df has a new bool column 'is_representative' = True for selected rows.
    excluded_df has 'exclusion_reason' = 'duplicate_md5' or 'duplicate_phash'.
    """
    kept_df = manifest_df.copy()
    kept_df["is_representative"] = False
    excluded_rows = []

    if duplicates_df.empty or "method" not in duplicates_df.columns:
        if logger:
            logger.info("No duplicate clusters found; all rows marked as representatives")
        kept_df["is_representative"] = True
        return kept_df, pd.DataFrame(columns=kept_df.columns.tolist() + ["exclusion_reason"])

    duplicates_dataset_col = _resolve_dataset_column(duplicates_df)
    manifest_keys = set(_row_keys(manifest_df))
    md5_duplicates = duplicates_df[duplicates_df["method"] == "md5"]
    phash_duplicates = duplicates_df[duplicates_df["method"] == "phash"]

    md5_representatives: set[tuple[str, str]] = set()

    if not md5_duplicates.empty:
        md5_clusters = md5_duplicates.groupby("cluster_id")
        for cluster_id, cluster_rows in md5_clusters:
            cluster_manifest = cluster_rows[
                _row_keys(cluster_rows, dataset_col=duplicates_dataset_col).isin(manifest_keys)
            ]
            if cluster_manifest.empty:
                continue

            representative = _select_representative(cluster_manifest)
            md5_representatives.add(representative)

            for _, row in cluster_manifest.iterrows():
                row_key = _row_key(row, dataset_col=duplicates_dataset_col)
                if row_key != representative:
                    excluded_rows.append({
                        "file_path": row["file_path"],
                        "dataset_name": row.get(duplicates_dataset_col, ""),
                        "exclusion_reason": "duplicate_md5",
                    })

        if logger:
            logger.info(
                "Processed %d MD5 clusters; %d representatives selected",
                md5_duplicates["cluster_id"].nunique(),
                len(md5_representatives),
            )

    phash_removed_count = 0
    if not phash_duplicates.empty:
        phash_clusters = phash_duplicates.groupby("cluster_id")
        for cluster_id, cluster_rows in phash_clusters:
            cluster_manifest = cluster_rows[
                _row_keys(cluster_rows, dataset_col=duplicates_dataset_col).isin(manifest_keys)
            ]
            if cluster_manifest.empty:
                continue

            has_md5_rep = any(
                _row_key(row, dataset_col=duplicates_dataset_col) in md5_representatives
                for _, row in cluster_manifest.iterrows()
            )
            if has_md5_rep:
                for _, row in cluster_manifest.iterrows():
                    row_key = _row_key(row, dataset_col=duplicates_dataset_col)
                    if row_key not in md5_representatives:
                        excluded_rows.append({
                            "file_path": row["file_path"],
                            "dataset_name": row.get(duplicates_dataset_col, ""),
                            "exclusion_reason": "duplicate_phash",
                        })
                        phash_removed_count += 1

        if logger:
            logger.info("Processed pHash clusters; %d images removed due to pHash overlap", phash_removed_count)

    excluded_keys = {
        (str(row.get("dataset_name", "")), str(row["file_path"]))
        for row in excluded_rows
    }
    kept_row_keys = _row_keys(kept_df)
    kept_df.loc[kept_row_keys.isin(md5_representatives), "is_representative"] = True

    kept_df = kept_df[~kept_row_keys.isin(excluded_keys)].copy()
    kept_df["is_representative"] = True

    manifest_row_keys = _row_keys(manifest_df)
    excluded_df = manifest_df[manifest_row_keys.isin(excluded_keys)].copy()
    excluded_reason_map = {
        (str(row.get("dataset_name", "")), str(row["file_path"])): row["exclusion_reason"]
        for row in excluded_rows
    }
    excluded_df["exclusion_reason"] = _row_keys(excluded_df).map(excluded_reason_map)

    if logger:
        logger.info(
            "Dedup policy applied: %d rows kept, %d rows excluded",
            len(kept_df),
            len(excluded_df),
        )

    return kept_df, excluded_df


def _select_representative(cluster_rows: pd.DataFrame) -> tuple[str, str]:
    """Select representative from cluster using priority rules.

    Priority: (a) label richness, (b) has split info, (c) alphabetical file_path.
    """
    cluster = cluster_rows.copy()

    if "canonical_label" in cluster.columns:
        cluster["richness"] = cluster["canonical_label"].apply(_label_richness_score)
    else:
        cluster["richness"] = 0

    has_split = pd.Series(True, index=cluster.index)
    if "split" in cluster.columns:
        has_split = cluster["split"] != "unspecified"

    cluster["_has_split"] = has_split.astype(int)
    dataset_col = _resolve_dataset_column(cluster)
    sort_cols = ["richness", "_has_split", "file_path"]
    ascending = [False, False, True]
    if dataset_col in cluster.columns:
        sort_cols.insert(2, dataset_col)
        ascending.insert(2, True)
    cluster = cluster.sort_values(sort_cols, ascending=ascending)

    return _row_key(cluster.iloc[0], dataset_col=dataset_col)


def _label_richness_score(label: str) -> int:
    """Returns 2 for principal labels, 1 for Benign, 0 for Unknown."""
    if label in {"LUAD", "LUSC", "LCLC", "Normal", "Malignant"}:
        return 2
    if label == "Benign":
        return 1
    return 0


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
