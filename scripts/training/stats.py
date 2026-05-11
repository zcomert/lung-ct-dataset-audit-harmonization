"""Statistical tests for confirmatory CNN comparison.

Implements (plan-cnn-2.md §5):
- Shapiro-Wilk normality
- Wilcoxon signed-rank (paired across seeds, architecture fixed)
- Friedman omnibus + Nemenyi post-hoc (3 architectures, config fixed)
- Cliff's delta effect size
- Holm correction (multi-comparison)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats as sps


def shapiro_wilk(values: np.ndarray) -> tuple[float, float]:
    """Return (W, p). Requires n >= 3."""
    if len(values) < 3:
        return float("nan"), float("nan")
    w, p = sps.shapiro(values)
    return float(w), float(p)


def wilcoxon_signed_rank(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """Paired Wilcoxon signed-rank. Returns (W, p)."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if len(a) != len(b) or len(a) < 2:
        return float("nan"), float("nan")
    diff = a - b
    if np.allclose(diff, 0):
        return 0.0, 1.0
    try:
        res = sps.wilcoxon(a, b, zero_method="wilcox", alternative="two-sided", correction=False)
        return float(res.statistic), float(res.pvalue)
    except ValueError:
        return float("nan"), float("nan")


def friedman_test(*samples: np.ndarray) -> tuple[float, float]:
    """Friedman omnibus across k related samples. Returns (chi2, p)."""
    arrs = [np.asarray(s, dtype=np.float64) for s in samples]
    if len(arrs) < 3 or len({len(a) for a in arrs}) != 1:
        return float("nan"), float("nan")
    chi2, p = sps.friedmanchisquare(*arrs)
    return float(chi2), float(p)


def nemenyi_posthoc(samples: list[np.ndarray]) -> pd.DataFrame:
    """Nemenyi post-hoc using scikit-posthocs. samples is list[k] of arrays of length n."""
    import scikit_posthocs as sp

    arr = np.array(samples).T  # shape (n, k)
    return sp.posthoc_nemenyi_friedman(arr)


def cliffs_delta(a: np.ndarray, b: np.ndarray) -> float:
    """Cliff's delta = (#(a>b) - #(a<b)) / (n_a * n_b). Range: [-1, 1]."""
    a = np.asarray(a)
    b = np.asarray(b)
    if len(a) == 0 or len(b) == 0:
        return float("nan")
    gt = (a[:, None] > b[None, :]).sum()
    lt = (a[:, None] < b[None, :]).sum()
    return float((gt - lt) / (len(a) * len(b)))


def cliffs_delta_magnitude(d: float) -> str:
    ad = abs(d)
    if ad < 0.147:
        return "negligible"
    if ad < 0.33:
        return "small"
    if ad < 0.474:
        return "medium"
    return "large"


def holm_correction(pvalues: list[float]) -> list[float]:
    """Holm-Bonferroni step-down adjusted p-values, preserving input order."""
    p = np.asarray(pvalues, dtype=np.float64)
    n = len(p)
    if n == 0:
        return []
    order = np.argsort(p)
    adj = np.empty(n, dtype=np.float64)
    running_max = 0.0
    for rank, idx in enumerate(order):
        candidate = (n - rank) * p[idx]
        running_max = max(running_max, candidate)
        adj[idx] = min(running_max, 1.0)
    return adj.tolist()
