"""Noise metrics."""

from __future__ import annotations

from typing import Any, Dict

import cv2
import numpy as np

try:
    import pywt
except Exception:  # pragma: no cover
    pywt = None


def calculate_local_variance_metrics(img_gray: np.ndarray) -> Dict[str, Any]:
    h, w = img_gray.shape[:2]
    if min(h, w) < 7:
        return {"local_variance_median": None}

    img_f = img_gray.astype(np.float32)
    mean = cv2.blur(img_f, (7, 7))
    mean_sq = cv2.blur(img_f * img_f, (7, 7))
    var_map = mean_sq - mean * mean
    return {"local_variance_median": float(np.median(var_map))}


def calculate_noise_metrics(img_gray: np.ndarray) -> Dict[str, Any]:
    local_variance = calculate_local_variance_metrics(img_gray)
    if pywt is None:
        return {"wavelet_noise_mad": None, **local_variance}
    try:
        if min(img_gray.shape) < 4:
            return {"wavelet_noise_mad": None, **local_variance}
        coeffs = pywt.dwt2(img_gray.astype(np.float32), "db1")
        _, (lh, hl, hh) = coeffs
        if hh.size == 0:
            return {"wavelet_noise_mad": None, **local_variance}
        noise_mad = np.median(np.abs(hh - np.median(hh)))
        return {"wavelet_noise_mad": float(noise_mad), **local_variance}
    except Exception:
        return {"wavelet_noise_mad": None, **local_variance}
