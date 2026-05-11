"""Statistical utilities for QC analysis."""

from __future__ import annotations

import logging
from itertools import combinations
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.stats import kruskal

try:
    import scikit_posthocs as sp
except Exception:  # pragma: no cover
    sp = None

try:
    import pingouin as pg
except Exception:  # pragma: no cover
    pg = None

try:
    from scipy.linalg import sqrtm
except Exception:  # pragma: no cover
    sqrtm = None

try:
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold
    from sklearn.preprocessing import StandardScaler
except Exception:  # pragma: no cover
    LogisticRegression = None
    roc_auc_score = None
    StratifiedKFold = None
    StandardScaler = None


def summary_stats(
    df: pd.DataFrame,
    metrics: Iterable[str],
    group_col: str = "dataset_name",
) -> pd.DataFrame:
    rows = []
    for group_name, group in df.groupby(group_col, sort=True):
        for metric in metrics:
            if metric not in group.columns:
                continue
            values = group[metric].dropna()
            if values.empty:
                continue
            median = float(values.median())
            iqr = float(values.quantile(0.75) - values.quantile(0.25))
            rows.append(
                {
                    group_col: group_name,
                    "metric": metric,
                    "median": median,
                    "iqr": iqr,
                    "n": int(values.shape[0]),
                }
            )
    summary_df = pd.DataFrame(rows)
    if not summary_df.empty:
        summary_df = summary_df.sort_values([group_col, "metric"])
    return summary_df


def compute_cliffs_delta(x: np.ndarray, y: np.ndarray) -> float:
    if x.size == 0 or y.size == 0:
        return float("nan")
    if pg is not None:
        try:
            return float(pg.compute_effsize(x, y, eftype="cliff"))
        except Exception:
            pass
    x_sorted = np.sort(x)
    y_sorted = np.sort(y)
    n = x_sorted.size
    m = y_sorted.size
    greater = 0
    less = 0
    i = 0
    j = 0
    while i < n and j < m:
        if x_sorted[i] > y_sorted[j]:
            greater += n - i
            j += 1
        elif x_sorted[i] < y_sorted[j]:
            less += m - j
            i += 1
        else:
            val = x_sorted[i]
            i2 = i
            while i2 < n and x_sorted[i2] == val:
                i2 += 1
            j2 = j
            while j2 < m and y_sorted[j2] == val:
                j2 += 1
            i = i2
            j = j2
    return (greater - less) / float(n * m)


def kruskal_dunn_effects(
    df: pd.DataFrame,
    metrics: Iterable[str],
    group_col: str = "dataset_name",
    alpha: float = 0.05,
    logger: Optional[logging.Logger] = None,
) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for metric in metrics:
        if metric not in df.columns:
            continue
        metric_df = df[[group_col, metric]].dropna()
        grouped = {
            name: grp[metric].values
            for name, grp in metric_df.groupby(group_col, sort=True)
        }
        grouped = {k: v for k, v in grouped.items() if v.size > 0}
        if len(grouped) < 2:
            continue

        names = sorted(grouped.keys())
        arrays = [grouped[name] for name in names]
        stat, p_value = kruskal(*arrays)
        rows.append(
            {
                "metric": metric,
                "test": "kruskal",
                "group_a": None,
                "group_b": None,
                "statistic": float(stat),
                "p_value": float(p_value),
                "p_adjust": None,
                "cliff_delta": None,
            }
        )

        if p_value < alpha and sp is not None:
            dunn = sp.posthoc_dunn(
                metric_df,
                val_col=metric,
                group_col=group_col,
                p_adjust="holm",
            )
            for a, b in combinations(names, 2):
                rows.append(
                    {
                        "metric": metric,
                        "test": "dunn",
                        "group_a": a,
                        "group_b": b,
                        "statistic": None,
                        "p_value": float(dunn.loc[a, b]),
                        "p_adjust": "holm",
                        "cliff_delta": None,
                    }
                )
        elif p_value < alpha and logger is not None:
            logger.warning("scikit-posthocs not available; skipping Dunn for %s", metric)

        for a, b in combinations(names, 2):
            delta = compute_cliffs_delta(grouped[a], grouped[b])
            rows.append(
                {
                    "metric": metric,
                    "test": "cliff_delta",
                    "group_a": a,
                    "group_b": b,
                    "statistic": None,
                    "p_value": None,
                    "p_adjust": None,
                    "cliff_delta": float(delta),
                }
            )

    stats_df = pd.DataFrame(rows)
    if not stats_df.empty:
        stats_df = stats_df.sort_values(["metric", "test", "group_a", "group_b"], na_position="last")
    return stats_df


def _rbf_kernel(x: np.ndarray, y: np.ndarray, gamma: Optional[float] = None) -> np.ndarray:
    if gamma is None:
        gamma = 1.0 / max(1.0, x.shape[1])
    x_norm = np.sum(x * x, axis=1, keepdims=True)
    y_norm = np.sum(y * y, axis=1, keepdims=True)
    dist = x_norm - 2.0 * np.dot(x, y.T) + y_norm.T
    return np.exp(-gamma * dist)


def compute_mmd(x: np.ndarray, y: np.ndarray, gamma: Optional[float] = None) -> float:
    if x.size == 0 or y.size == 0:
        return float("nan")
    k_xx = _rbf_kernel(x, x, gamma)
    k_yy = _rbf_kernel(y, y, gamma)
    k_xy = _rbf_kernel(x, y, gamma)
    return float(k_xx.mean() + k_yy.mean() - 2.0 * k_xy.mean())


def compute_centroid_distance(x: np.ndarray, y: np.ndarray) -> float:
    if x.size == 0 or y.size == 0:
        return float("nan")
    cx = np.mean(x, axis=0)
    cy = np.mean(y, axis=0)
    return float(np.linalg.norm(cx - cy))


def compute_frechet_distance(x: np.ndarray, y: np.ndarray) -> float:
    if x.size == 0 or y.size == 0:
        return float("nan")
    if sqrtm is None:
        return float("nan")
    mu1 = np.mean(x, axis=0)
    mu2 = np.mean(y, axis=0)
    sigma1 = np.cov(x, rowvar=False)
    sigma2 = np.cov(y, rowvar=False)
    cov_mean = sqrtm(sigma1.dot(sigma2))
    if np.iscomplexobj(cov_mean):
        cov_mean = cov_mean.real
    diff = mu1 - mu2
    return float(diff.dot(diff) + np.trace(sigma1 + sigma2 - 2.0 * cov_mean))


def domain_classifier_auc(
    embeddings: np.ndarray,
    labels: np.ndarray,
    seed: int = 42,
    folds: int = 5,
) -> float:
    if (
        LogisticRegression is None
        or roc_auc_score is None
        or StratifiedKFold is None
        or StandardScaler is None
    ):
        return float("nan")

    unique = np.unique(labels)
    if unique.size < 2:
        return float("nan")

    skf = StratifiedKFold(n_splits=min(folds, len(labels)), shuffle=True, random_state=seed)
    aucs: List[float] = []

    for train_idx, test_idx in skf.split(embeddings, labels):
        x_train, x_test = embeddings[train_idx], embeddings[test_idx]
        y_train, y_test = labels[train_idx], labels[test_idx]

        scaler = StandardScaler()
        x_train = scaler.fit_transform(x_train)
        x_test = scaler.transform(x_test)

        clf = LogisticRegression(max_iter=1000, n_jobs=1)
        clf.fit(x_train, y_train)
        if len(unique) == 2:
            prob = clf.predict_proba(x_test)[:, 1]
            aucs.append(float(roc_auc_score(y_test, prob)))
        else:
            prob = clf.predict_proba(x_test)
            aucs.append(float(roc_auc_score(y_test, prob, multi_class="ovr")))

    return float(np.mean(aucs)) if aucs else float("nan")


def compute_domain_shift_metrics(
    embeddings: np.ndarray,
    labels: np.ndarray,
    seed: int = 42,
) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    unique = sorted(set(labels))
    if len(unique) < 2:
        return pd.DataFrame(rows)

    for a, b in combinations(unique, 2):
        mask_a = labels == a
        mask_b = labels == b
        emb_a = embeddings[mask_a]
        emb_b = embeddings[mask_b]
        auc = domain_classifier_auc(
            np.vstack([emb_a, emb_b]),
            np.array([0] * len(emb_a) + [1] * len(emb_b)),
            seed=seed,
        )
        rows.append(
            {
                "dataset_a": a,
                "dataset_b": b,
                "mmd": compute_mmd(emb_a, emb_b),
                "centroid_distance": compute_centroid_distance(emb_a, emb_b),
                "frechet_distance": compute_frechet_distance(emb_a, emb_b),
                "domain_auc": auc,
            }
        )

    return pd.DataFrame(rows)
