"""Artifact metrics (JPEG blockiness)."""

from __future__ import annotations

from typing import Any, Dict

import numpy as np


def calculate_blockiness(img_gray: np.ndarray, file_ext: str) -> Dict[str, Any]:
    if file_ext not in {"jpg", "jpeg"}:
        return {"jpeg_blockiness": None}

    h, w = img_gray.shape[:2]
    if h < 16 or w < 16:
        return {"jpeg_blockiness": None}

    img_f = img_gray.astype(np.float32)
    vert_diff = np.abs(np.diff(img_f, axis=1))
    hor_diff = np.abs(np.diff(img_f, axis=0))

    v_boundaries = np.arange(7, w - 1, 8)
    h_boundaries = np.arange(7, h - 1, 8)

    if v_boundaries.size == 0 and h_boundaries.size == 0:
        return {"jpeg_blockiness": 0.0}

    boundary_v_sum = float(np.sum(vert_diff[:, v_boundaries])) if v_boundaries.size else 0.0
    boundary_v_count = int(vert_diff.shape[0] * v_boundaries.size)
    boundary_h_sum = float(np.sum(hor_diff[h_boundaries, :])) if h_boundaries.size else 0.0
    boundary_h_count = int(h_boundaries.size * hor_diff.shape[1])

    boundary_sum = boundary_v_sum + boundary_h_sum
    boundary_count = boundary_v_count + boundary_h_count

    if boundary_count == 0:
        return {"jpeg_blockiness": 0.0}

    total_sum = float(np.sum(vert_diff) + np.sum(hor_diff))
    total_count = int(vert_diff.size + hor_diff.size)

    non_boundary_sum = total_sum - boundary_sum
    non_boundary_count = max(1, total_count - boundary_count)

    boundary_mean = boundary_sum / boundary_count
    non_boundary_mean = non_boundary_sum / non_boundary_count
    return {"jpeg_blockiness": float(boundary_mean / (non_boundary_mean + 1e-6))}
