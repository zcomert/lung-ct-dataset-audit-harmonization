"""Main orchestrator for the data harmonization pipeline.

Loads QC manifests, applies label schema and deduplication, assigns train/val/test
splits, processes images (resize, CLAHE, histogram matching), and writes all outputs
to the target directory.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

from tqdm import tqdm

from harmonize_core.logging_utils import get_logger
from harmonize_core.manifest_loader import load_manifests, load_duplicates
from harmonize_core.label_schema import apply_schema
from harmonize_core.dedup import apply_dedup_policy
from harmonize_core.histogram_match import build_reference_image
from harmonize_core.splitter import assign_splits
from harmonize_core.writer import (
    write_image,
    write_manifest,
    write_exclusions,
    write_summary,
    write_class_distribution,
    canonical_filename,
)
from harmonize_core.config import HarmonizeConfig


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Harmonize lung cancer CT image datasets into a unified, split-ready dataset.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--manifests",
        nargs="+",
        required=True,
        metavar="CSV",
        help="One or more qc_manifest.csv files to merge (e.g. outputs/*/qc_manifest.csv).",
    )
    parser.add_argument(
        "--duplicates",
        type=str,
        default="report/duplicate_details.csv",
        help="Path to duplicate_details.csv produced by run_report.py.",
    )
    parser.add_argument(
        "--datasets-root",
        type=str,
        default="datasets",
        help="Root directory that contains the individual dataset folders.",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default="harmonized-dataset",
        help="Output directory for the harmonized dataset and all report files.",
    )
    parser.add_argument(
        "--schema",
        type=str,
        choices=["A", "B"],
        default="A",
        help=(
            "Label schema to apply. "
            "A = {Normal, Malignant, Benign}; "
            "B = {Normal, LUAD, LUSC, LCLC, Benign}."
        ),
    )
    parser.add_argument(
        "--target-size",
        type=int,
        default=512,
        help="Target spatial resolution (square) in pixels.",
    )
    parser.add_argument(
        "--apply-clahe",
        action="store_true",
        help="Apply CLAHE contrast enhancement to each image.",
    )
    parser.add_argument(
        "--apply-hist-match",
        action="store_true",
        help="Apply histogram matching towards the reference dataset mean histogram.",
    )
    parser.add_argument(
        "--reference-dataset",
        type=str,
        default=None,
        help="Dataset name used as the histogram-matching reference (e.g. iq-othnccd).",
    )
    parser.add_argument(
        "--split-ratios",
        nargs=3,
        type=float,
        default=[0.70, 0.15, 0.15],
        metavar=("TRAIN", "VAL", "TEST"),
        help="Train / validation / test split ratios (must sum to 1.0).",
    )
    parser.add_argument(
        "--random-seed",
        type=int,
        default=42,
        help="Random seed for reproducible splits and reference sampling.",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=4,
        help="Number of parallel worker threads for image processing.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logger = get_logger("run_harmonize")

    # ------------------------------------------------------------------
    # 1. Load manifests
    # ------------------------------------------------------------------
    manifest_df = load_manifests(args.manifests, logger)

    # ------------------------------------------------------------------
    # 2. Load duplicates
    # ------------------------------------------------------------------
    duplicates_df = load_duplicates(args.duplicates, logger)

    # ------------------------------------------------------------------
    # 3. Apply label schema → (kept_df, schema_excluded_df)
    # ------------------------------------------------------------------
    kept_df, schema_excluded_df = apply_schema(manifest_df, args.schema, logger)

    # ------------------------------------------------------------------
    # 4. Apply dedup policy → (deduped_df, dedup_excluded_df)
    # ------------------------------------------------------------------
    deduped_df, dedup_excluded_df = apply_dedup_policy(kept_df, duplicates_df, logger)

    # ------------------------------------------------------------------
    # 5. Build reference histogram for histogram matching (optional)
    # ------------------------------------------------------------------
    reference_img = None
    if args.apply_hist_match and args.reference_dataset:
        ref_rows = deduped_df[deduped_df["dataset_name"] == args.reference_dataset]
        if len(ref_rows) > 0:
            reference_img = build_reference_image(
                [
                    str(Path(args.datasets_root) / r["dataset_name"] / r["file_path"])
                    for _, r in ref_rows.iterrows()
                ],
                seed=args.random_seed,
                logger=logger,
            )
        else:
            logger.warning(
                "Reference dataset '%s' not found in deduped manifest; "
                "histogram matching will be skipped.",
                args.reference_dataset,
            )

    # ------------------------------------------------------------------
    # 6. Assign train / val / test splits
    # ------------------------------------------------------------------
    split_df = assign_splits(
        deduped_df,
        duplicates_df,
        ratios=tuple(args.split_ratios),
        random_seed=args.random_seed,
        logger=logger,
    )

    # ------------------------------------------------------------------
    # 7. Build HarmonizeConfig
    # ------------------------------------------------------------------
    config = HarmonizeConfig(
        target_size=args.target_size,
        apply_clahe=args.apply_clahe,
        clahe_clip_limit=2.0,
        clahe_tile_size=8,
        apply_hist_match=args.apply_hist_match,
        reference_dataset=args.reference_dataset,
        schema=args.schema,
        split_ratios=tuple(args.split_ratios),
        random_seed=args.random_seed,
        num_workers=args.num_workers,
        out_dir=args.out_dir,
    )

    # ------------------------------------------------------------------
    # 8. Process and write images (parallel with tqdm)
    # ------------------------------------------------------------------
    out_records: list[tuple[int, str | None]] = []
    failed = 0

    with ThreadPoolExecutor(max_workers=args.num_workers) as executor:
        futures: dict = {
            executor.submit(
                write_image,
                str(Path(args.datasets_root) / row["dataset_name"] / row["file_path"]),
                args.out_dir,
                row["assigned_split"],
                row["harmonized_label"],
                canonical_filename(
                    row.get("dataset_name", "ds"),
                    Path(row["file_path"]).stem,
                    row["file_path"],
                ),
                config,
                reference_img,
                None,  # no per-thread logger
            ): (idx, row)
            for idx, row in split_df.iterrows()
        }

        for future in tqdm(
            as_completed(futures),
            total=len(futures),
            desc="Processing images",
        ):
            idx, _row = futures[future]
            result = future.result()
            if result is None:
                failed += 1
                out_records.append((idx, None))
            else:
                out_records.append((idx, result))

    # Attach output_path to split_df
    idx_to_path: dict[int, str | None] = {idx: path for idx, path in out_records}
    split_df["output_path"] = split_df.index.map(idx_to_path)

    # ------------------------------------------------------------------
    # 9. Write manifest, exclusions, class distribution
    # ------------------------------------------------------------------
    write_manifest(split_df, args.out_dir)
    write_exclusions(schema_excluded_df, dedup_excluded_df, args.out_dir)
    write_class_distribution(split_df, args.out_dir)

    # ------------------------------------------------------------------
    # 10. Build and write run summary
    # ------------------------------------------------------------------
    summary = {
        "total_input": len(manifest_df),
        "excluded_schema": len(schema_excluded_df),
        "excluded_dedup": len(dedup_excluded_df),
        "total_harmonized": len(split_df),
        "failed_writes": failed,
        "schema": args.schema,
        "target_size": args.target_size,
        "apply_clahe": args.apply_clahe,
        "apply_hist_match": args.apply_hist_match,
        "reference_dataset": args.reference_dataset,
        "split_ratios": args.split_ratios,
        "random_seed": args.random_seed,
        "timestamp": datetime.now().isoformat(),
    }
    write_summary(summary, args.out_dir)

    logger.info(
        "Done. %d images harmonized. %d failed.",
        len(split_df) - failed,
        failed,
    )


if __name__ == "__main__":
    main()
