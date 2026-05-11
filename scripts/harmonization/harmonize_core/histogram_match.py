from __future__ import annotations

import random
from typing import List

import numpy as np


def build_reference_image(
    image_paths: List[str], sample_n: int = 500, seed: int = 42, logger=None
) -> np.ndarray:
    """Sample grayscale images and return a 1D reference intensity distribution."""
    rng = random.Random(seed)

    sample_paths = (
        image_paths if len(image_paths) <= sample_n else rng.sample(image_paths, sample_n)
    )

    stacked = []
    for fpath in sample_paths:
        try:
            img = np.load(fpath) if fpath.endswith(".npy") else None

            if img is None:
                import cv2
                img = cv2.imread(fpath, cv2.IMREAD_GRAYSCALE)

            if img is not None and img.ndim == 2:
                stacked.append(img.flatten())
        except Exception as e:
            if logger:
                logger.warning(f"Failed to load {fpath}: {e}")

    if not stacked:
        raise ValueError("No valid grayscale images found in image_paths")

    reference = np.concatenate(stacked)
    return reference


def match_histogram(img: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Match a grayscale image to a grayscale reference intensity distribution."""
    src = img.astype(np.uint8, copy=False)
    ref = np.asarray(reference).astype(np.uint8, copy=False).ravel()

    if src.ndim != 2:
        raise ValueError(f"Expected 2D grayscale image, got shape {src.shape}")
    if ref.size == 0:
        raise ValueError("Reference histogram is empty")

    src_values, src_inverse, src_counts = np.unique(
        src.ravel(), return_inverse=True, return_counts=True
    )
    ref_values, ref_counts = np.unique(ref, return_counts=True)

    src_quantiles = np.cumsum(src_counts).astype(np.float64)
    src_quantiles /= src_quantiles[-1]

    ref_quantiles = np.cumsum(ref_counts).astype(np.float64)
    ref_quantiles /= ref_quantiles[-1]

    matched_values = np.interp(src_quantiles, ref_quantiles, ref_values)
    matched = matched_values[src_inverse].reshape(src.shape)

    return np.clip(np.rint(matched), 0, 255).astype(np.uint8)
