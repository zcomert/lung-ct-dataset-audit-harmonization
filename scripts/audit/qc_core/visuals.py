"""Visualization helpers for QC reporting."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

try:
    import seaborn as sns  # noqa: E402
except Exception:  # pragma: no cover
    sns = None

from qc_core.utils import safe_gray, to_uint8


def save_figure(fig: plt.Figure, path: Path, dpi: int = 300) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def _select_group_col(df: pd.DataFrame) -> str:
    if "dataset_name" in df.columns and df["dataset_name"].nunique() > 1:
        return "dataset_name"
    if "canonical_label" in df.columns:
        return "canonical_label"
    return "raw_label"


def _read_image(root_path: Path, rel_path: str) -> Optional[np.ndarray]:
    path = Path(rel_path)
    if not path.is_absolute():
        path = root_path / path
    if not path.exists():
        return None
    return cv2.imread(str(path), cv2.IMREAD_UNCHANGED)


def figure_1_montage(
    df: pd.DataFrame,
    root_path: Path,
    per_label: int = 6,
    max_labels: int = 4,
    seed: int = 42,
) -> plt.Figure:
    path_col = "full_path" if "full_path" in df.columns else "file_path"
    label_col = "canonical_label" if "canonical_label" in df.columns else "raw_label"
    groups = (
        df.groupby(label_col)[path_col]
        .apply(list)
        .sort_values(key=lambda s: s.map(len), ascending=False)
    )
    labels = list(groups.index)[:max_labels]
    if not labels:
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.axis("off")
        ax.text(0.5, 0.5, "No labels found.", ha="center")
        return fig

    rng = np.random.default_rng(seed)
    nrows = len(labels)
    ncols = per_label
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 2.2, nrows * 2.2))
    axes = np.atleast_2d(axes)

    for row, label in enumerate(labels):
        files = groups[label]
        if len(files) > per_label:
            files = list(rng.choice(files, size=per_label, replace=False))
        else:
            files = list(files)
        if len(files) < per_label:
            files.extend([None] * (per_label - len(files)))

        for col, rel_path in enumerate(files):
            ax = axes[row, col]
            ax.axis("off")
            if rel_path is None:
                continue
            img = _read_image(root_path, rel_path)
            if img is None:
                continue
            img_gray = safe_gray(img)
            img_8u = to_uint8(img_gray)
            img_rgb = cv2.cvtColor(img_8u, cv2.COLOR_GRAY2RGB)
            ax.imshow(img_rgb, cmap="gray")

        axes[row, 0].set_ylabel(str(label), fontsize=9)

    fig.suptitle("Figure 1: Dataset montage", y=1.02)
    return fig


def figure_2_intensity_histograms(histograms: Dict[str, np.ndarray]) -> plt.Figure:
    names = sorted(histograms.keys())
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    x = np.arange(next(iter(histograms.values())).shape[0])
    for name in names:
        hist = histograms[name]
        total = hist.sum()
        density = hist / total if total > 0 else hist
        ax.step(x, density, where="mid", label=name)
    ax.set_title("Figure 2: Intensity histograms")
    ax.set_xlabel("Intensity (0-255)")
    ax.set_ylabel("Density")
    ax.legend()
    return fig


def figure_3_sharpness_noise(df: pd.DataFrame) -> plt.Figure:
    metrics = [
        "laplacian_variance",
        "tenengrad_gradient",
        "edge_density",
        "wavelet_noise_mad",
        "local_variance_median",
    ]
    available = [m for m in metrics if m in df.columns]
    rows = max(1, len(available))
    fig, axes = plt.subplots(rows, 1, figsize=(8, max(3, rows * 2.4)))
    axes = np.atleast_1d(axes)
    group_col = _select_group_col(df)

    for idx, metric in enumerate(available):
        subset = df[[group_col, metric]].dropna()
        ax = axes[idx]
        if subset.empty:
            ax.axis("off")
            ax.text(0.5, 0.5, f"No data for {metric}", ha="center")
            continue
        if sns is not None:
            sns.boxplot(data=subset, x=group_col, y=metric, ax=ax)
            ax.set_title(metric)
            ax.tick_params(axis="x", rotation=30)
        else:
            group_values = sorted(subset[group_col].unique())
            labels = [str(x) for x in group_values]
            data = [subset[subset[group_col] == value][metric].values for value in group_values]
            ax.boxplot(data, labels=labels, showfliers=False)
            ax.set_title(metric)
            ax.tick_params(axis="x", rotation=30)

    fig.suptitle("Figure 3: Sharpness & noise distributions", y=1.02)
    return fig


def figure_4_blockiness_clipping(df: pd.DataFrame) -> plt.Figure:
    has_blockiness = "jpeg_blockiness" in df.columns and df["jpeg_blockiness"].notna().any()
    has_clip = "clip_rate_low" in df.columns and "clip_rate_high" in df.columns
    has_clip = has_clip and (df["clip_rate_low"].notna().any() or df["clip_rate_high"].notna().any())

    if has_blockiness and has_clip:
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        ax_left, ax_right = axes
        blockiness = df["jpeg_blockiness"].dropna()
        ax_left.hist(blockiness, bins=30, color="slategray", alpha=0.8)
        ax_left.set_title("JPEG blockiness")
        ax_left.set_xlabel("Blockiness ratio")

        clip_low = df["clip_rate_low"].dropna()
        clip_high = df["clip_rate_high"].dropna()
        if not clip_low.empty:
            ax_right.hist(clip_low, bins=30, alpha=0.6, label="clip_rate_low")
        if not clip_high.empty:
            ax_right.hist(clip_high, bins=30, alpha=0.6, label="clip_rate_high")
        ax_right.set_title("Clipping rates")
        ax_right.set_xlabel("Rate")
        ax_right.legend()
        fig.suptitle("Figure 4: JPEG blockiness & clipping", y=1.02)
        return fig

    fig, ax = plt.subplots(figsize=(6, 4))
    if has_clip:
        clip_low = df["clip_rate_low"].dropna()
        clip_high = df["clip_rate_high"].dropna()
        if not clip_low.empty:
            ax.hist(clip_low, bins=30, alpha=0.6, label="clip_rate_low")
        if not clip_high.empty:
            ax.hist(clip_high, bins=30, alpha=0.6, label="clip_rate_high")
        ax.set_title("Clipping rates")
        ax.set_xlabel("Rate")
        ax.legend()
    elif has_blockiness:
        blockiness = df["jpeg_blockiness"].dropna()
        ax.hist(blockiness, bins=30, color="slategray", alpha=0.8)
        ax.set_title("JPEG blockiness")
        ax.set_xlabel("Blockiness ratio")
    else:
        ax.axis("off")
        ax.text(0.5, 0.5, "No blockiness or clipping data", ha="center")
    fig.suptitle("Figure 4: JPEG blockiness & clipping", y=1.02)
    return fig


def figure_5_coverage_examples(
    df: pd.DataFrame,
    root_path: Path,
    max_examples: int = 12,
) -> plt.Figure:
    metric = None
    if "center_energy_fraction" in df.columns:
        metric = "center_energy_fraction"
    elif "foreground_fraction" in df.columns:
        metric = "foreground_fraction"

    if metric is None:
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.axis("off")
        ax.text(0.5, 0.5, "No coverage metrics found", ha="center")
        return fig

    path_col = "full_path" if "full_path" in df.columns else "file_path"
    subset = df[[path_col, metric]].dropna().sort_values(metric)
    subset = subset.head(max_examples)
    files = subset[path_col].tolist()
    values = subset[metric].tolist()

    cols = 4
    rows = int(np.ceil(len(files) / cols)) if files else 1
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.4, rows * 2.4))
    axes = np.atleast_2d(axes)

    for idx, (rel_path, value) in enumerate(zip(files, values)):
        ax = axes[idx // cols, idx % cols]
        ax.axis("off")
        img = _read_image(root_path, rel_path)
        if img is None:
            ax.text(0.5, 0.5, "Missing image", ha="center")
            continue
        img_gray = safe_gray(img)
        img_8u = to_uint8(img_gray)
        ax.imshow(img_8u, cmap="gray")
        ax.set_title(f"{metric}={value:.3f}", fontsize=8)

    for idx in range(len(files), rows * cols):
        axes[idx // cols, idx % cols].axis("off")

    fig.suptitle("Figure 5: Coverage/Crop examples (lowest metrics)", y=1.02)
    return fig


def figure_6_domain_shift_heatmap(distance_df: pd.DataFrame) -> plt.Figure:
    if distance_df.empty:
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.axis("off")
        ax.text(0.5, 0.5, "No domain shift metrics", ha="center")
        return fig

    if set(["dataset_a", "dataset_b", "mmd"]).issubset(distance_df.columns):
        pivot = distance_df.pivot(index="dataset_a", columns="dataset_b", values="mmd")
        pivot = pivot.fillna(0.0)
        labels = sorted(set(pivot.index.tolist()) | set(pivot.columns.tolist()))
        matrix = np.zeros((len(labels), len(labels)), dtype=float)
        for i, a in enumerate(labels):
            for j, b in enumerate(labels):
                if a == b:
                    continue
                val = 0.0
                if a in pivot.index and b in pivot.columns:
                    val = float(pivot.loc[a, b])
                elif b in pivot.index and a in pivot.columns:
                    val = float(pivot.loc[b, a])
                matrix[i, j] = val
    else:
        labels = distance_df.index.tolist()
        matrix = distance_df.values

    fig, ax = plt.subplots(figsize=(6, 5))
    if sns is not None:
        sns.heatmap(matrix, xticklabels=labels, yticklabels=labels, cmap="viridis", ax=ax)
    else:
        im = ax.imshow(matrix, cmap="viridis")
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=45, ha="right")
        ax.set_yticks(range(len(labels)))
        ax.set_yticklabels(labels)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_title("Figure 6: Domain shift heatmap")
    return fig


def figure_7_embedding_scatter(
    embeddings: np.ndarray,
    labels: np.ndarray,
) -> plt.Figure:
    if embeddings.size == 0:
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.axis("off")
        ax.text(0.5, 0.5, "No embeddings available", ha="center")
        return fig

    if embeddings.shape[1] > 2:
        try:
            from sklearn.decomposition import PCA

            emb_2d = PCA(n_components=2).fit_transform(embeddings)
        except Exception:
            emb_2d = embeddings[:, :2]
    else:
        emb_2d = embeddings

    fig, ax = plt.subplots(figsize=(6, 5))
    if sns is not None:
        sns.scatterplot(x=emb_2d[:, 0], y=emb_2d[:, 1], hue=labels, ax=ax, s=18, linewidth=0)
    else:
        unique_labels = sorted(set(labels))
        colors = plt.cm.tab20(np.linspace(0, 1, max(1, len(unique_labels))))
        color_map = dict(zip(unique_labels, colors))
        for label in unique_labels:
            mask = labels == label
            ax.scatter(
                emb_2d[mask, 0],
                emb_2d[mask, 1],
                s=18,
                linewidth=0,
                color=color_map[label],
                label=label,
                alpha=0.85,
            )
    ax.set_title("Figure 7: Embedding visualization")
    ax.set_xlabel("Dim 1")
    ax.set_ylabel("Dim 2")
    ax.legend(markerscale=1.2, bbox_to_anchor=(1.02, 1), loc="upper left")
    return fig
