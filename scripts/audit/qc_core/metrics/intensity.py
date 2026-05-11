"""Intensity metrics."""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np
from scipy.stats import kurtosis, skew

from qc_core.utils import to_uint8


def calculate_entropy(img_gray: np.ndarray) -> Optional[float]:
    if img_gray.size == 0:
        return None
    img_8u = to_uint8(img_gray)
    hist = np.bincount(img_8u.ravel(), minlength=256).astype(np.float64)
    total = hist.sum()
    if total <= 0:
        return None
    prob = hist / total
    return float(-np.sum(prob * np.log2(prob + 1e-12)))


def determine_clip_thresholds(img_gray: np.ndarray) -> Tuple[float, float]:
    dtype = img_gray.dtype
    if np.issubdtype(dtype, np.integer):
        info = np.iinfo(dtype)
        return float(info.min), float(info.max)

    if img_gray.size == 0:
        return 0.0, 0.0

    data_min = float(np.min(img_gray))
    data_max = float(np.max(img_gray))
    if data_min >= 0.0 and data_max <= 1.0:
        return 0.0, 1.0
    if data_min >= 0.0 and data_max <= 255.0:
        return 0.0, 255.0
    return data_min, data_max


def calculate_intensity_metrics(img_gray: np.ndarray) -> Dict[str, Any]:
    flat = img_gray.astype(np.float64).ravel()
    if flat.size == 0:
        return {
            "intensity_mean": None,
            "intensity_std": None,
            "intensity_skew": None,
            "intensity_kurtosis": None,
            "intensity_p1": None,
            "intensity_p5": None,
            "intensity_p50": None,
            "intensity_p95": None,
            "intensity_p99": None,
            "dynamic_range_p95_p5": None,
            "dynamic_range_p99_p1": None,
            "shannon_entropy": None,
            "clip_rate_low": None,
            "clip_rate_high": None,
        }

    mean_val = float(np.mean(flat))
    std_val = float(np.std(flat))
    if std_val < 1e-8:
        skew_val = 0.0
        kurt_val = 0.0
    else:
        skew_val = float(skew(flat, bias=False))
        kurt_val = float(kurtosis(flat, bias=False))

    p1, p5, p50, p95, p99 = np.percentile(flat, [1, 5, 50, 95, 99]).astype(float)

    low_thr, high_thr = determine_clip_thresholds(img_gray)
    eps = 1e-6
    clip_low = float(np.mean(flat <= (low_thr + eps)))
    clip_high = float(np.mean(flat >= (high_thr - eps)))

    return {
        "intensity_mean": mean_val,
        "intensity_std": std_val,
        "intensity_skew": skew_val,
        "intensity_kurtosis": kurt_val,
        "intensity_p1": p1,
        "intensity_p5": p5,
        "intensity_p50": p50,
        "intensity_p95": p95,
        "intensity_p99": p99,
        "dynamic_range_p95_p5": float(p95 - p5),
        "dynamic_range_p99_p1": float(p99 - p1),
        "shannon_entropy": calculate_entropy(img_gray),
        "clip_rate_low": clip_low,
        "clip_rate_high": clip_high,
    }
