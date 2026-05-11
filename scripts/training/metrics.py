"""Classification metrics (macro-F1, macro-AUC, accuracy, per-class S/S/P, CM)."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def _per_class_specificity(cm: np.ndarray) -> np.ndarray:
    """Specificity = TN / (TN + FP) per class, computed from confusion matrix."""
    n_classes = cm.shape[0]
    spec = np.zeros(n_classes, dtype=np.float64)
    total = cm.sum()
    for c in range(n_classes):
        tp = cm[c, c]
        fn = cm[c, :].sum() - tp
        fp = cm[:, c].sum() - tp
        tn = total - tp - fn - fp
        spec[c] = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    return spec


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray,
    label_space: list[str],
) -> dict:
    """Compute the full metric bundle for the test set.

    y_true: integer labels (n,)
    y_pred: argmax predictions (n,)
    y_proba: per-class probabilities (n, K)
    label_space: ordered class names; len == K
    """
    n_classes = len(label_space)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(n_classes)))

    per_class_recall = recall_score(
        y_true, y_pred, labels=list(range(n_classes)), average=None, zero_division=0
    )
    per_class_precision = precision_score(
        y_true, y_pred, labels=list(range(n_classes)), average=None, zero_division=0
    )
    per_class_f1 = f1_score(
        y_true, y_pred, labels=list(range(n_classes)), average=None, zero_division=0
    )
    per_class_specificity = _per_class_specificity(cm)

    # Macro AUC: only meaningful with at least 2 classes; OvR.
    if n_classes >= 2 and y_proba is not None:
        try:
            if n_classes == 2:
                auc = roc_auc_score(y_true, y_proba[:, 1])
            else:
                auc = roc_auc_score(
                    y_true, y_proba, multi_class="ovr", average="macro",
                    labels=list(range(n_classes)),
                )
        except ValueError:
            auc = float("nan")
    else:
        auc = float("nan")

    out = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=list(range(n_classes)), average="macro", zero_division=0)),
        "macro_precision": float(precision_score(y_true, y_pred, labels=list(range(n_classes)), average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_true, y_pred, labels=list(range(n_classes)), average="macro", zero_division=0)),
        "macro_auc": float(auc),
        "per_class": {
            label_space[i]: {
                "precision": float(per_class_precision[i]),
                "sensitivity": float(per_class_recall[i]),
                "specificity": float(per_class_specificity[i]),
                "f1": float(per_class_f1[i]),
            }
            for i in range(n_classes)
        },
        "confusion_matrix": cm.tolist(),
        "n_test": int(len(y_true)),
    }
    return out


def bootstrap_macro_f1(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n_classes: int,
    resamples: int = 1000,
    seed: int = 42,
) -> tuple[float, float]:
    """Return (lo, hi) 95% bootstrap CI for macro-F1."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    if n == 0:
        return float("nan"), float("nan")
    stats = np.empty(resamples, dtype=np.float64)
    labels = list(range(n_classes))
    for i in range(resamples):
        idx = rng.integers(0, n, size=n)
        stats[i] = f1_score(
            y_true[idx], y_pred[idx], labels=labels, average="macro", zero_division=0
        )
    lo, hi = np.percentile(stats, [2.5, 97.5])
    return float(lo), float(hi)
