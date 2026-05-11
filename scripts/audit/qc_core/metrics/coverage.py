"""Coverage metrics."""

from __future__ import annotations

from typing import Any, Dict

import cv2
import numpy as np

from qc_core.utils import to_uint8


def calculate_center_energy_metrics(img_gray: np.ndarray) -> Dict[str, Any]:
    h, w = img_gray.shape[:2]
    if h == 0 or w == 0:
        return {"center_energy_fraction": None, "outer_energy_fraction": None}

    energy = img_gray.astype(np.float32)
    energy = energy * energy
    total = float(np.sum(energy))
    if total <= 0:
        return {"center_energy_fraction": 0.0, "outer_energy_fraction": 1.0}

    center_h = max(1, int(h * 0.5))
    center_w = max(1, int(w * 0.5))
    y0 = max(0, (h - center_h) // 2)
    x0 = max(0, (w - center_w) // 2)
    center_energy = float(np.sum(energy[y0 : y0 + center_h, x0 : x0 + center_w]))
    center_fraction = center_energy / total
    return {
        "center_energy_fraction": center_fraction,
        "outer_energy_fraction": 1.0 - center_fraction,
    }


def calculate_content_metrics(img_gray: np.ndarray) -> Dict[str, Any]:
    try:
        if img_gray.size == 0:
            raise ValueError("Empty image")
        img_8u = to_uint8(img_gray)
        if np.var(img_8u) < 1e-6:
            _, mask = cv2.threshold(img_8u, 127, 255, cv2.THRESH_BINARY)
        else:
            _, mask = cv2.threshold(
                img_8u, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
            )
        metrics = {"foreground_fraction": float(np.mean(mask > 0))}
        metrics.update(calculate_center_energy_metrics(img_gray))
        return metrics
    except Exception:
        return {
            "foreground_fraction": None,
            "center_energy_fraction": None,
            "outer_energy_fraction": None,
        }
