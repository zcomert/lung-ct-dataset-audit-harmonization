"""Sharpness metrics."""

from __future__ import annotations

from typing import Dict, Optional

import cv2
import numpy as np


def calculate_sharpness_metrics(img_gray: np.ndarray) -> Dict[str, Optional[float]]:
    if img_gray.size == 0 or min(img_gray.shape) < 3:
        return {
            "laplacian_variance": None,
            "tenengrad_gradient": None,
            "edge_density": None,
        }

    img_f = img_gray.astype(np.float32)
    lap = cv2.Laplacian(img_f, cv2.CV_32F)
    lap_var = float(lap.var())

    gx = cv2.Sobel(img_f, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(img_f, cv2.CV_32F, 0, 1, ksize=3)
    grad_energy = float(np.mean(gx * gx + gy * gy))

    mag = np.sqrt(gx * gx + gy * gy)
    edge_thresh = np.percentile(mag, 90)
    edge_density = float(np.mean(mag > edge_thresh))

    return {
        "laplacian_variance": lap_var,
        "tenengrad_gradient": grad_energy,
        "edge_density": edge_density,
    }
