# Data-Centric Audit and Harmonization Framework for Reproducible Lung Cancer CT Classification Across Public Datasets

This repository contains the reproducibility package for the manuscript
*"Data-Centric Audit and Harmonization Framework for Reproducible Lung Cancer CT
Classification Across Public Datasets."* It distributes the manifests, split
indices, hash records, training logs, and pipeline source code required to
audit, harmonize, and re-train the five corpus configurations (C1–C5) reported
in the paper. Image files from the four source datasets are **not** included
here; they must be obtained from their original public sources and are subject
to their own licenses.

## Summary

Starting from four publicly available display-space chest CT corpora
(chest-ct-scan, kaggle-ct, IQ-OTH/NCCD, lung-cancer) comprising 4,444 images,
the pipeline performs:

1. **Manifest construction** — deterministic per-corpus indexing.
2. **Quality audit** — structural integrity, MD5/pHash duplicate scanning,
   embedding-space separability probes.
3. **Schema harmonization** — canonical label-space reconciliation
   (LUAD, LUSC, LCLC, Normal).
4. **Duplicate-aware residual construction** — cross-corpus dedup at MD5 and
   pHash level (Hamming threshold 6).
5. **Cluster-controlled splitting** — image-level train/valid/test splits in
   which no pHash near-duplicate cluster spans splits.
6. **Downstream evaluation** — five seeds × three architectures (ResNet-50,
   DenseNet-121, EfficientNet-B0) across configurations C1–C5.

The retained, post-harmonization corpus contains **1,252 records** (chest-ct-scan
847, IQ-OTH/NCCD 405); kaggle-ct and lung-cancer contributed no retained
records after harmonization.

## Repository structure

```
lung-ct-dataset-audit-harmonization/
├── README.md
├── LICENSE              # MIT — applies to scripts/
├── LICENSE-DATA         # CC-BY-4.0 — applies to manifests/, splits/, hashes/, logs/ (CSV/JSON tables only)
├── CITATION.cff
├── manifests/           # Per-config manifests (C1–C5) + exclusion tables
├── splits/              # Derived split indices for C5 + cross-config summary
├── hashes/              # MD5 / pHash records and harmonization summary
├── logs/                # 75 training-run artifacts (config, metrics, training log, predictions)
└── scripts/
    ├── audit/           # QC pipeline (qc_core/) + run_qc_pass / run_phash_sensitivity / run_report
    ├── harmonization/   # Harmonization pipeline (harmonize_core/) + run_harmonize
    ├── training/        # CNN training pipeline (data, models, train, metrics, stats, utils) + config.yaml
    └── batch/           # Windows .bat orchestration scripts
```

## Data sources

The image data themselves are **not redistributed**. Obtain them from:

- **chest-ct-scan** — Kaggle: *Chest CT-Scan images Dataset* (Mohammed Hany).
- **kaggle-ct** — Kaggle: *The IQ-OTH/NCCD lung cancer dataset* / *Lung cancer*
  variant releases as cited in the manuscript.
- **IQ-OTH/NCCD** — original Iraq-Oncology Teaching Hospital / National Center
  for Cancer Diseases release.
- **lung-cancer** — Kaggle: *Lung cancer dataset* (per references in the
  manuscript).

After downloading, place each dataset under a local `datasets/` directory and
update the paths in `scripts/training/config.yaml` and the relevant
`run_*.py` invocations.

## Reproduction

> All commands assume Python 3.10+, a CUDA-capable GPU (training), and Windows
> PowerShell. Install audit/harmonization dependencies and training
> dependencies in separate virtual environments.

### Step 1 — Install dependencies

```powershell
pip install -r scripts/audit/../harmonization/requirements.txt   # harmonization deps
pip install -r scripts/training/requirements.txt                 # training deps
```

(`scripts/audit` reuses the harmonization requirements file.)

### Step 2 — Run the quality audit

```powershell
python scripts/audit/run_qc_pass.py
python scripts/audit/run_phash_sensitivity.py
python scripts/audit/run_report.py
```

Outputs: structural integrity report, MD5/pHash duplicate inventory, embedding
samples, sensitivity tables. Compare against `hashes/duplicate_details.csv` and
`hashes/qc_run_metadata.json` distributed here.

### Step 3 — Run harmonization

```powershell
python scripts/harmonization/run_harmonize.py
```

Outputs: harmonized manifest, exclusion tables, class distribution,
duplicate-cluster-controlled train/valid/test split. Compare against
`manifests/harmonized_manifest_full.csv`,
`manifests/excluded_due_to_schema.csv`,
`manifests/excluded_due_to_duplication.csv`, and
`hashes/harmonization_summary.json`.

### Step 4 — Train and evaluate

For each configuration C1–C5, each architecture
{`resnet50`, `densenet121`, `efficientnet_b0`}, and each seed
{17, 42, 123, 256, 2026}:

```powershell
python scripts/training/train.py --config scripts/training/config.yaml `
    --manifest manifests/<config>.csv --arch <arch> --seed <seed>
```

Aggregated metrics: `logs/all_metrics.csv`; paired Wilcoxon / Cliff's δ
comparisons: `logs/stat_comparisons.csv`.

## Manifest column dictionary

| Column | Description |
|---|---|
| `config_id` | One of c1, c2, c3, c4, c5. |
| `seed` | Stratified split seed (`fixed` for native splits and for C5). |
| `split` | `train`, `valid`, or `test`. |
| `canonical_label` | Harmonized class: `LUAD`, `LUSC`, `LCLC`, or `Normal`. |
| `raw_label` | Original label string from the source corpus. |
| `relative_path` | Path to the image (post-harmonization for C5). |
| `file_path` | Absolute path on the author's filesystem (kept for traceability). |

## Citation

If you use this repository, please cite the manuscript and this artifact.
Machine-readable metadata is in [`CITATION.cff`](CITATION.cff).

## Licensing

- **Source code** (`scripts/`): MIT License — see [`LICENSE`](LICENSE).
- **Data tables** (`manifests/`, `splits/`, `hashes/`, and CSV/JSON files in
  `logs/`): Creative Commons Attribution 4.0 International (CC-BY-4.0) — see
  [`LICENSE-DATA`](LICENSE-DATA).
- **Original images**: governed by their respective source-dataset licenses
  and **not redistributed** here.

## Contact

Correspondence: comertzafer@gmail.com
