"""Configuration objects for QC pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class QCPassConfig:
    min_dim: int = 64
    max_dim: int = 4096
    max_aspect: float = 4.0
    skip_frequency: bool = False
    skip_blockiness: bool = False
    bins: int = 256
    image_extensions: List[str] = field(
        default_factory=lambda: [".png", ".jpg", ".jpeg", ".bmp", ".tiff"]
    )


@dataclass
class EmbeddingConfig:
    model_name: str = "resnet50"
    batch_size: int = 32
    device: str = "cpu"
    cache_dir: str = "cache/embeddings"
    max_samples: Optional[int] = 2000
    image_size: int = 224
    seed: int = 42
    stratify_cols: Optional[List[str]] = None
    use_timm: bool = True


@dataclass
class DuplicateConfig:
    hash_size: int = 8
    phash_size: int = 32
    # Hamming distance threshold for pHash near-duplicate clustering on the 64-bit
    # DCT-based hash (8x8 low-frequency band). Default 6 corresponds to ~9.4% bit
    # difference, a conventional operating point for pHash near-duplicate detection
    # (Zauner, 2010). Justified for this study by the threshold sensitivity sweep
    # in run_phash_sensitivity.py (Supplementary Table S2).
    hamming_threshold: int = 6


@dataclass
class ReportConfig:
    seed: int = 42
    bins: int = 256
    embedding: EmbeddingConfig = field(default_factory=EmbeddingConfig)
    duplicates: DuplicateConfig = field(default_factory=DuplicateConfig)
