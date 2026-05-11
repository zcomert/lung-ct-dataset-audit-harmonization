"""Frequency-domain metrics."""

from __future__ import annotations

from typing import Any, Dict

import numpy as np


def calculate_frequency_metrics(img_gray: np.ndarray) -> Dict[str, Any]:
    try:
        h, w = img_gray.shape[:2]
        if min(h, w) < 32:
            return {"high_freq_energy_ratio": None}

        img_f = img_gray.astype(np.float64)
        img_f = img_f - np.mean(img_f)
        fft = np.fft.fftshift(np.fft.fft2(img_f))
        power = np.abs(fft) ** 2

        cy, cx = h // 2, w // 2
        y, x = np.ogrid[:h, :w]
        radius = np.sqrt((y - cy) ** 2 + (x - cx) ** 2)
        cutoff = 0.25 * float(min(h, w))
        high_energy = float(np.sum(power[radius >= cutoff]))
        total_energy = float(np.sum(power))
        if total_energy <= 0:
            return {"high_freq_energy_ratio": None}
        return {"high_freq_energy_ratio": high_energy / total_energy}
    except Exception:
        return {"high_freq_energy_ratio": None}
