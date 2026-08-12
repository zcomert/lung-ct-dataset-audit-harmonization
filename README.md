<h1 align="center">lung-ct-dataset-audit-harmonization</h1>

<p align="center">
  <b>Data-Centric Audit and Harmonization Framework for Reproducible<br>
  Lung Cancer CT Classification Across Public Datasets</b>
</p>

<p align="center">
  <img alt="License: MIT (code)" src="https://img.shields.io/badge/code-MIT-blue.svg">
  <img alt="Data: CC BY 4.0" src="https://img.shields.io/badge/data-CC%20BY%204.0-lightgrey.svg">
  <img alt="Python 3.9+" src="https://img.shields.io/badge/python-3.9%2B-blue.svg">
  <img alt="PyTorch 2.4.1" src="https://img.shields.io/badge/pytorch-2.4.1-ee4c2c.svg">
  <img alt="75/75 runs shipped" src="https://img.shields.io/badge/training%20runs%20shipped-75%2F75-brightgreen.svg">
  <img alt="TÜBİTAK 125E063" src="https://img.shields.io/badge/T%C3%9CB%C4%B0TAK-125E063-ed1c24.svg">
</p>

<p align="center">
  <a href="#what-the-results-actually-show">Results</a> ·
  <a href="#installation">Installation</a> ·
  <a href="#data-sources">Data sources</a> ·
  <a href="#reproducing-the-results">Reproduce</a> ·
  <a href="#evaluation-design">Design</a> ·
  <a href="#known-issues-in-this-artifact">Known issues</a> ·
  <a href="#limitations">Limitations</a> ·
  <a href="#funding-and-acknowledgment">Funding</a>
</p>

---

This repository is the reproducibility package for the manuscript *"Data-Centric
Audit and Harmonization Framework for Reproducible Lung Cancer CT Classification
Across Public Datasets."* It distributes the manifests, split indices, hash
records, per-run training logs, and pipeline source code needed to audit,
harmonize, and re-evaluate five corpus configurations (C1–C5) built from four
public lung CT corpora. Image files are **not** included; they must be
obtained from their original public sources and remain subject to those
sources' own licenses.

> [!NOTE]
> Every number in the C1–C5 comparison table below can be recomputed from the
> per-run artifacts shipped in `logs/` **without a GPU and without the image
> data** — see [Reproducing the results](#reproducing-the-results). Retraining
> from scratch does need a CUDA GPU and the four source datasets.

## What the results actually show

Starting from 4,444 pooled images across four sources, schema filtering
removes 801 images and cross-source MD5/pHash deduplication (Hamming
threshold 6) removes a further 2,391 — **53.8% of the pooled pool is
cross-source duplicate or near-duplicate**. The retained, harmonized corpus
(**C5**, this artifact) has 1,252 images from two of the four sources
(chest-ct-scan 847, IQ-OTH/NCCD 405; kaggle-ct and lung-cancer contribute
zero retained images after dedup).

| Configuration | Architecture | macro-F1 (mean ± SD, 5 seeds) |
| :--- | :--- | :---: |
| C1 — chest-ct-scan, native split | ResNet-50 | 0.8083 ± 0.0343 |
| C1 — chest-ct-scan, native split | EfficientNet-B0 | 0.8098 ± 0.0352 |
| C1 — chest-ct-scan, native split | DenseNet-121 | 0.9160 ± 0.0219 |
| **C5 — harmonized (this artifact)** | ResNet-50 | 0.9461 ± 0.0182 |
| **C5 — harmonized (this artifact)** | EfficientNet-B0 | 0.9443 ± 0.0108 |
| **C5 — harmonized (this artifact)** | DenseNet-121 | **0.9629 ± 0.0101** |

<sub>C1 and C5 are the only two of the five configurations that share the
same four-class label space (LUAD/LUSC/LCLC/Normal), which is what makes
them the direct comparison. Full C1–C5 × 3-architecture × 5-seed table:
[`logs/all_metrics.csv`](logs/all_metrics.csv).</sub>

- Every one of the 15 matched (architecture, seed) pairs favors C5 over C1;
  Cliff's δ = −1.00 (large) for all three architectures.
- A domain-classifier trained on frozen ResNet-50 embeddings separates
  IQ-OTH/NCCD from the other three sources at AUC ≥ 0.828, while
  chest-ct-scan vs. kaggle-ct is barely separable (AUC = 0.284,
  MMD = 6.1 × 10⁻⁵) — nominally four independent sources, in practice closer
  to two.

> [!IMPORTANT]
> The C1-vs-C5 comparison is **descriptive, not confirmatory**. With only 5
> paired seeds, a two-sided Wilcoxon signed-rank test has a p-value floor of
> 1/16 = 0.0625 regardless of effect size, and after Holm correction across
> the 3-architecture family no comparison reaches α = 0.05
> (`logs/stat_comparisons.csv`). Cite the Cliff's δ and the raw per-seed
> spread, not a p-value.

> [!WARNING]
> A follow-up audit (a companion Work Package 2 study reusing this artifact)
> found that the perceptual-hash cluster constraint on the shipped C5 split
> was not actually enforced — see [Limitations](#limitations) before you
> reuse `splits/c5_test.csv` as a leakage-free test set.

## Installation

```bash
git clone https://github.com/zcomert/lung-ct-dataset-audit-harmonization.git
cd lung-ct-dataset-audit-harmonization
```

The audit/harmonization pipeline and the training pipeline have separate,
non-overlapping dependency sets (the training side pins CUDA-specific
PyTorch wheels). Install them in **separate virtual environments**:

```bash
# audit + harmonization (CPU-only, scripts/audit reuses this file directly)
pip install -r scripts/harmonization/requirements.txt

# training (CUDA 11.8 build of PyTorch; edit the --extra-index-url in the
# file if you need a different CUDA/CPU build)
pip install -r scripts/training/requirements.txt
```

## Data sources

The image data themselves are **not redistributed**. Obtain them from:

- **chest-ct-scan** — Kaggle: *Chest CT-Scan images Dataset* (Mohamed Hany).
- **kaggle-ct** — Kaggle release cited in the manuscript as *Lung CT and
  Histopathological Images Dataset*.
- **IQ-OTH/NCCD** — original Iraq-Oncology Teaching Hospital / National
  Center for Cancer Diseases lung cancer dataset release.
- **lung-cancer** — Kaggle release cited in the manuscript as *Lung Cancer
  CT*.

After downloading, place each dataset under a local `datasets/` directory
(`datasets/chest-ct-scan/`, `datasets/kaggle-ct/`, `datasets/iq-othnccd/`,
`datasets/lung-cancer/`) so the paths match the commands below.

## Reproducing the results

### Without a GPU, without the image data

`logs/` ships all 75 per-run artifacts (`config_used.yaml`, `metrics.json`,
`training_log.csv`, `predictions_test.csv` for every config × architecture ×
seed combination), plus the pre-aggregated `logs/all_metrics.csv` and
`logs/stat_comparisons.csv`. The results table above is a direct read of
these files:

```python
import pandas as pd
df = pd.read_csv("logs/all_metrics.csv")
df.groupby(["config_id", "arch"])["macro_f1"].agg(["mean", "std"])
```

The statistical routines behind `stat_comparisons.csv` (Shapiro-Wilk,
Wilcoxon signed-rank, Friedman, Nemenyi, Cliff's δ, Holm correction) are
plain functions in [`scripts/training/stats.py`](scripts/training/stats.py)
— import them directly against `logs/all_metrics.csv` to recheck any number.

### Audit and harmonization (needs the four source datasets, CPU-only)

```powershell
# Step 1 — QC pass, once per source dataset
python scripts\audit\run_qc_pass.py --dataset-root datasets\chest-ct-scan --output-dir outputs\chest-ct-scan
python scripts\audit\run_qc_pass.py --dataset-root datasets\kaggle-ct     --output-dir outputs\kaggle-ct
python scripts\audit\run_qc_pass.py --dataset-root datasets\iq-othnccd   --output-dir outputs\iq-othnccd
python scripts\audit\run_qc_pass.py --dataset-root datasets\lung-cancer  --output-dir outputs\lung-cancer

# Step 2 — cross-corpus report: duplicate inventory, embedding-space probe
python scripts\audit\run_report.py `
    --inputs outputs\chest-ct-scan\qc_manifest.csv outputs\kaggle-ct\qc_manifest.csv `
             outputs\iq-othnccd\qc_manifest.csv outputs\lung-cancer\qc_manifest.csv `
    --datasets-root datasets --out-dir report --embedding-model resnet50 --embedding-device cpu

# Step 3 — pHash-threshold sensitivity check
python scripts\audit\run_phash_sensitivity.py --datasets-root datasets --out-dir report

# Step 4 — harmonize (schema A, 512x512, CLAHE + histogram match to IQ-OTH/NCCD)
python scripts\harmonization\run_harmonize.py `
    --manifests outputs\chest-ct-scan\qc_manifest.csv outputs\kaggle-ct\qc_manifest.csv `
                outputs\iq-othnccd\qc_manifest.csv outputs\lung-cancer\qc_manifest.csv `
    --duplicates report\duplicate_details.csv --datasets-root datasets --out-dir harmonized-dataset `
    --schema A --target-size 512 --apply-clahe --apply-hist-match `
    --reference-dataset iq-othnccd --split-ratios 0.70 0.15 0.15 --random-seed 42
```

Compare your run's outputs against the shipped
[`hashes/qc_run_metadata.json`](hashes/qc_run_metadata.json) (exact
parameters and package versions of the original run) and
[`hashes/harmonization_summary.json`](hashes/harmonization_summary.json)
(4,444 → 3,643 → 1,252 record counts). Run any script with `--help` for the
complete flag reference; only the flags that differ from their defaults are
shown above.

### Full retraining (needs a GPU and the harmonized dataset)

`scripts/training/` ships the **training and statistics core** used to
produce every file in `logs/` — `train_one_run(...)` in
[`train.py`](scripts/training/train.py) runs one (config, architecture, seed)
combination end to end (AdamW, cosine schedule with warmup, early stopping on
validation macro-F1, bootstrap CI on the test macro-F1). It is a library
function, not a standalone CLI: the batch orchestrators in
[`scripts/batch/`](scripts/batch/) call a `run_train_all.py` sweep driver
that lived in the authors' local working copy and is **not part of this
package** (see [Known issues](#known-issues-in-this-artifact)). To retrain
from scratch, either recreate a thin sweep script that calls
`train_one_run()` for each of the 5 configs × 3 architectures × 5 seeds
using [`config.yaml`](scripts/training/config.yaml) as a template (rewriting
its dataset paths for your machine first), or treat the shipped `logs/` as
the ground truth and use it as described above.

## Evaluation design

- **Five configurations.** C1/C2 use each source's own native split as
  shipped (contaminated cross-split duplicates included — a stress test, not
  a recommended baseline). C3/C4 use 5-seed stratified 70/15/15 splits on
  sources with no native split. C5 is the harmonized, cross-source,
  duplicate-controlled corpus this pipeline produces.
- **Three architectures** (ResNet-50, DenseNet-121, EfficientNet-B0) ×
  **five fixed seeds** (17, 42, 123, 256, 2026) per configuration, 224×224
  input, ImageNet normalization, AdamW, cosine LR with warmup, early stopping
  on validation macro-F1 (patience 8), weighted cross-entropy for class
  imbalance.
- **Metrics**: accuracy, macro-F1 (with a 1,000-resample bootstrap 95% CI),
  macro precision/recall/AUC, and full per-class precision/sensitivity/
  specificity/F1 (see the column dictionary below).
- **Statistics**: Shapiro-Wilk normality per (config, architecture) cell,
  paired Wilcoxon signed-rank and Cliff's δ for the C1-vs-C5 comparison,
  Friedman + Nemenyi across the 5-configuration family, Holm correction
  within each comparison family.

## Repository layout

<details>
<summary>Click to expand</summary>

```
lung-ct-dataset-audit-harmonization/
├── README.md
├── LICENSE              # MIT — applies to scripts/
├── LICENSE-DATA         # CC-BY-4.0 — applies to manifests/, splits/, hashes/, logs/ (CSV/JSON only)
├── CITATION.cff
├── assets/
│   └── tubitak-logo.svg
├── manifests/           # Per-config manifests (C1–C5) + exclusion tables + hash manifest
├── splits/              # Derived split indices for C5 + cross-config summary
├── hashes/              # MD5 / pHash duplicate inventory, run metadata, harmonization summary
├── logs/                # 75 training-run artifacts + all_metrics.csv + stat_comparisons.csv
└── scripts/
    ├── audit/           # QC pipeline (qc_core/) + run_qc_pass / run_phash_sensitivity / run_report
    ├── harmonization/   # Harmonization pipeline (harmonize_core/) + run_harmonize
    ├── training/        # Training + statistics core (data, models, train, metrics, stats, utils)
    └── batch/           # Windows .bat scripts from the authors' working copy (see Known issues)
```

</details>

## Manifest and log column dictionary

**`manifests/*.csv`, `splits/*.csv`**

| Column | Description |
| :--- | :--- |
| `config_id` | One of `c1`, `c2`, `c3`, `c4`, `c5`. |
| `seed` | Stratified split seed (`fixed` for native splits and for C5). |
| `split` | `train`, `valid`, or `test`. |
| `canonical_label` | Harmonized class: `LUAD`, `LUSC`, `LCLC`, `Normal` (schema A also produces `Benign`/`Malignant` for C3/C4). |
| `raw_label` | Original label string from the source corpus. |
| `relative_path` | Path to the image (post-harmonization for C5). |
| `file_path` | Absolute path on the authors' filesystem (kept for traceability only). |

**`logs/all_metrics.csv`** (one row per config × architecture × seed, 75 rows)

| Column group | Contents |
| :--- | :--- |
| `config_id`, `arch`, `seed`, `n_test` | Run identity and test-set size. |
| `accuracy`, `macro_f1`, `macro_precision`, `macro_recall`, `macro_auc` | Test-set aggregate metrics. |
| `macro_f1_ci_lo`, `macro_f1_ci_hi` | 1,000-resample bootstrap 95% CI on macro-F1. |
| `best_val_macro_f1`, `epochs_used`, `training_time_sec` | Training dynamics (early-stopping epoch, wall-clock time). |
| `pc_<CLASS>_precision/sensitivity/specificity/f1` | Per-class metrics; class set depends on `config_id`'s label space. |

**`logs/stat_comparisons.csv`**: `block` identifies the test
(`shapiro_wilk`, `wilcoxon`, `cliffs_delta`, `friedman`, `nemenyi`, ...);
remaining columns are the test's inputs/outputs (`statistic_W`, `p_value`,
`p_adj`, `effect_size_delta`, `effect_magnitude`).

## Known issues in this artifact

These do not affect the audit/harmonization counts or the C1–C5 comparison
above, which were computed on the pre-split pool, but they will affect
anyone trying to run the pipeline scripts as shipped:

- **`scripts/batch/*.bat` reference scripts that are not in this package.**
  They call `scripts\run_train_all.py`, `run_build_manifests.py`,
  `run_aggregate.py`, `run_stats.py`, `run_render.py`, and
  `run_render_supplementary.py`, none of which exist under `scripts/` here —
  they were part of the authors' larger local `cnn-experiments/` working
  copy. Use the direct CLI scripts under `scripts/audit/` and
  `scripts/harmonization/` instead; for training, see
  [Full retraining](#full-retraining-needs-a-gpu-and-the-harmonized-dataset)
  above.
- **`scripts/training/config.yaml` hardcodes the authors' local paths**
  (`project.root`, and per-dataset `root:` entries under a
  `ip-1-kalite-analizi/` layout that this package does not ship). Rewrite
  these before use.
- **`run_harmonize.py --schema`'s help text does not match its own shipped
  output.** The CLI documents `A = {Normal, Malignant, Benign}` and
  `B = {Normal, LUAD, LUSC, LCLC, Benign}`, but the run that actually
  produced C5 (`hashes/harmonization_summary.json`, `"schema": "A"`) yields
  `{LUAD, LUSC, LCLC, Normal}` — matching this repository's own description
  of "Schema A" everywhere else. Trust the shipped manifests over the
  argparse help string; `--schema A` is the flag that reproduces C5.

## Limitations

> [!WARNING]
> Read this before reusing `splits/c5_*.csv` as a benchmark test set.

- **The shipped C5 split has cross-split near-duplicate leakage.** The
  pHash-cluster-aware constraint intended for the train/valid/test split was
  not effectively enforced: upstream deduplication had already reduced every
  retained image to a singleton cluster, so the constraint was satisfied
  vacuously. Recomputing 64-bit perceptual hashes directly on the 1,252
  retained images finds 743 cross-split near-duplicate pairs (Hamming ≤ 6);
  **111 of the 190 `c5_test.csv` images (58.4%) have a near-duplicate in
  `c5_train.csv` or `c5_valid.csv`**, concentrated in the Normal class
  (68/72) and in the IQ-OTH/NCCD source (59/61). No pair is byte- or
  pixel-identical; the nearest pairs are consecutive-numbered files
  consistent with neighboring slices from the same scan. A companion
  Work Package 2 study found that re-evaluating under repeated
  group-aware cross-validation (grouping by recomputed perceptual-hash
  cluster) costs roughly 4.5–7.0 macro-F1 points relative to the fixed
  split — i.e., the table above is optimistic as a leakage-free estimate,
  and should be read as a **contamination-controlled but not
  patient-independent** comparison. No patient identifiers exist for any of
  the four sources, so full patient-level independence cannot be verified or
  ruled out even after hash-based deduplication.
- **Two of four "independent" sources are not independent.** chest-ct-scan
  and kaggle-ct are nearly indistinguishable in embedding space
  (AUC = 0.284) and contribute the bulk of the cross-source MD5/pHash
  duplicates; treat results reported against "four public datasets" as
  effectively closer to two or three independent corpora.
- **C5's label space is source-confounded.** All LUAD/LUSC/LCLC images in C5
  come from chest-ct-scan; only the Normal class is multi-source. Any
  chest-ct-scan-vs-IQ-OTH/NCCD source signal that survives harmonization is
  entangled with the cancer-subtype-vs-Normal decision for three of the four
  classes.
- **Display-space images only.** Both retained sources (chest-ct-scan,
  IQ-OTH/NCCD) are distributed as 8-bit display-space rasters, not DICOM;
  Hounsfield-unit windowing cannot be applied, and slice-selection
  provenance is undocumented.
- See [Known issues](#known-issues-in-this-artifact) for artifact-level
  reproducibility gaps (missing sweep driver, hardcoded config paths,
  stale `--schema` help text).

## Funding and Acknowledgment

<table>
<tr>
<td width="130" align="center" valign="middle">
  <img src="assets/tubitak-logo.svg" alt="TÜBİTAK" width="90">
</td>
<td valign="middle">

This work was supported by the **Scientific and Technological Research
Council of Türkiye (TÜBİTAK)** under the **1001 – Scientific and
Technological Research Projects Funding Program**, project number
**125E063**.

The funder had no role in study design, data analysis, interpretation, or
the decision to publish.

</td>
</tr>
</table>

## Citation

If you use this repository, please cite the manuscript and this artifact.
Machine-readable metadata is in [`CITATION.cff`](CITATION.cff), which GitHub
renders as a "Cite this repository" button.

> [!NOTE]
> **Open item, not yet resolved:** the manuscript title and single-author
> byline currently in `CITATION.cff` ("Data-Centric Audit and Harmonization
> Framework...", Cömert only) do not match the title and author list of the
> manuscript actually under review at the target SCI-E journal ("Auditing
> Dataset Independence and Harmonizing Public Lung Cancer CT Corpora for
> Reproducible AI Research"; Çoban, Cömert, Toğaçar, Karaoğlan, Mangan,
> Arslan Aksu, Şengür). `CITATION.cff` should be updated to match the
> submitted manuscript once the executor confirms the final title and author
> order.

## Licensing

- **Source code** (`scripts/`): MIT License — see [`LICENSE`](LICENSE).
- **Data tables** (`manifests/`, `splits/`, `hashes/`, and CSV/JSON files in
  `logs/`): Creative Commons Attribution 4.0 International (CC-BY-4.0) — see
  [`LICENSE-DATA`](LICENSE-DATA).
- **Original images**: governed by their respective source-dataset licenses
  and **not redistributed** here.
- **TÜBİTAK logo** (`assets/tubitak-logo.svg`): sourced from Wikimedia
  Commons (originally published by TÜBİTAK); remains the trademark of
  TÜBİTAK and is used here only to acknowledge funding.

## Contact

Correspondence: comertzafer@gmail.com
