from __future__ import annotations

import cv2
import numpy as np
from typing import Optional


def load_image(filepath: str) -> np.ndarray:
    """Load image with cv2.IMREAD_UNCHANGED. Raises IOError if fails."""
    img = cv2.imread(filepath, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise IOError(f"Failed to load image: {filepath}")
    return img


def alpha_composite(img: np.ndarray) -> np.ndarray:
    """If RGBA, flatten alpha onto white background → RGB. Passthrough otherwise."""
    if img.ndim == 3 and img.shape[2] == 4:
        rgb = img[:, :, :3]
        alpha = img[:, :, 3].astype(np.float32) / 255.0
        white_bg = np.ones_like(rgb, dtype=np.float32) * 255

        composited = np.zeros_like(rgb, dtype=np.float32)
        for c in range(3):
            composited[:, :, c] = alpha * rgb[:, :, c] + (1 - alpha) * white_bg[:, :, c]

        return composited.astype(np.uint8)
    return img


def to_grayscale(img: np.ndarray) -> np.ndarray:
    """Convert to single-channel uint8 grayscale."""
    if img.ndim == 2:
        return img
    elif img.ndim == 3:
        if img.shape[2] == 1:
            return img[:, :, 0]
        elif img.shape[2] == 3:
            return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        elif img.shape[2] == 4:
            rgb = alpha_composite(img)
            return cv2.cvtColor(rgb, cv2.COLOR_BGR2GRAY)

    raise ValueError(f"Unexpected image shape: {img.shape}")


def apply_clahe(img: np.ndarray, clip_limit: float = 2.0, tile_size: int = 8) -> np.ndarray:
    """Apply CLAHE to grayscale image."""
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile_size, tile_size))
    return clahe.apply(img)


def letterbox_resize(
    img: np.ndarray, target_size: int = 512, pad_value: int = 0
) -> np.ndarray:
    """Resize maintaining aspect ratio and pad to target_size×target_size."""
    h, w = img.shape[:2]
    scale = target_size / max(h, w)

    new_h = int(h * scale)
    new_w = int(w * scale)

    resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LANCZOS4)

    pad_h = target_size - new_h
    pad_w = target_size - new_w
    top = pad_h // 2
    bottom = pad_h - top
    left = pad_w // 2
    right = pad_w - left

    padded = cv2.copyMakeBorder(
        resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=pad_value
    )

    return padded


def process_image(
    filepath: str,
    target_size: int = 512,
    use_clahe: bool = False,
    clip_limit: float = 2.0,
    tile_size: int = 8,
    pad_value: int = 0,
    reference_hist: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Full pipeline: load → alpha composite → grayscale → CLAHE → [hist match] → letterbox.
    If reference_hist is provided, apply histogram matching after CLAHE.
    Returns processed 512×512 uint8 grayscale numpy array.
    """
    img = load_image(filepath)
    img = alpha_composite(img)
    img = to_grayscale(img)
    if use_clahe:
        img = apply_clahe(img, clip_limit=clip_limit, tile_size=tile_size)

    if reference_hist is not None:
        from .histogram_match import match_histogram
        img = match_histogram(img, reference_hist)

    img = letterbox_resize(img, target_size=target_size, pad_value=pad_value)

    return img
