"""Shared image utilities."""

from __future__ import annotations

import cv2
import numpy as np


def to_uint8(img: np.ndarray) -> np.ndarray:
    if img.dtype == np.uint8:
        return img
    img_f = img.astype(np.float32)
    min_val = float(np.min(img_f))
    max_val = float(np.max(img_f))
    if max_val - min_val < 1e-9:
        return np.zeros_like(img_f, dtype=np.uint8)
    scaled = (img_f - min_val) / (max_val - min_val)
    return (scaled * 255.0).astype(np.uint8)


def safe_gray(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return img
    if img.ndim == 3:
        channels = img.shape[2]
        if channels == 3:
            return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        if channels == 4:
            return cv2.cvtColor(img, cv2.COLOR_BGRA2GRAY)
        return img[:, :, 0]
    return np.array([], dtype=img.dtype)
