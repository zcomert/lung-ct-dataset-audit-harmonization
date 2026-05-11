"""Configuration objects for harmonization pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class HarmonizeConfig:
    target_size: int = 512
    apply_clahe: bool = False
    clahe_clip_limit: float = 2.0
    clahe_tile_size: int = 8
    apply_hist_match: bool = False
    reference_dataset: Optional[str] = None
    schema: str = "A"
    split_ratios: tuple = (0.70, 0.15, 0.15)
    random_seed: int = 42
    num_workers: int = 4
    pad_value: int = 0
    image_extensions: List[str] = field(
        default_factory=lambda: [".png", ".jpg", ".jpeg", ".bmp", ".tiff"]
    )
    out_dir: str = "harmonized-dataset"
