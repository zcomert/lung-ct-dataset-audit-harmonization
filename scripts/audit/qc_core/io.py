"""IO utilities for QC pipeline."""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import pandas as pd

KNOWN_SPLITS = {"train", "test", "valid", "val"}


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def normalize_label(raw_label: str) -> str:
    if not raw_label:
        return ""
    label = raw_label.lower().replace("\\", "/")
    label = re.sub(r"[\\/\s]+", ".", label)
    label = re.sub(r"[^a-z0-9.]+", ".", label)
    label = re.sub(r"\.{2,}", ".", label).strip(".")
    return label


def map_canonical_label(raw_label: str) -> str:
    label = normalize_label(raw_label)
    if "adenocarcinoma" in label:
        return "LUAD"
    if "squamous" in label:
        return "LUSC"
    if "normal" in label:
        return "Normal"
    if "benign" in label:
        return "Benign"
    if "malignant" in label or "malignancy" in label:
        return "Malignant"
    if "large.cell" in label or "largecell" in label:
        return "LCLC"
    return "Unknown"


def extract_split_and_label(path: Path, root_path: Path) -> Tuple[str, str]:
    parts = path.relative_to(root_path).parts
    if len(parts) <= 1:
        return "unspecified", "unspecified"

    first = parts[0].lower()
    if first in KNOWN_SPLITS:
        split = first
        label_parts = parts[1:-1]
    else:
        split = "unspecified"
        label_parts = parts[:-1]

    raw_label = "/".join(label_parts) if label_parts else "unspecified"
    return split, raw_label


def extract_label_components(raw_label: str) -> Dict[str, Any]:
    normalized = normalize_label(raw_label)
    tokens = normalized.split(".") if normalized else []
    spaced = " ".join(tokens)

    components = {
        "histology": None,
        "laterality": None,
        "lobe": None,
        "location": None,
        "t_stage": None,
        "n_stage": None,
        "m_stage": None,
        "stage_group": None,
    }

    if "adenocarcinoma" in normalized:
        components["histology"] = "adenocarcinoma"
    elif "squamous" in normalized:
        components["histology"] = "squamous"
    elif "large.cell" in normalized or "largecell" in normalized:
        components["histology"] = "large_cell"
    elif "benign" in normalized:
        components["histology"] = "benign"
    elif "malignant" in normalized or "malignancy" in normalized:
        components["histology"] = "malignant"
    elif "normal" in normalized:
        components["histology"] = "normal"

    if "left" in tokens:
        components["laterality"] = "left"
    elif "right" in tokens:
        components["laterality"] = "right"

    if "upper" in tokens:
        components["lobe"] = "upper"
    elif "middle" in tokens:
        components["lobe"] = "middle"
    elif "lower" in tokens:
        components["lobe"] = "lower"

    if "hilum" in tokens:
        components["location"] = "hilum"

    t_match = re.search(r"\bt\d+[a-z]?\b", spaced)
    if t_match:
        components["t_stage"] = t_match.group(0).upper()
    n_match = re.search(r"\bn\d+[a-z]?\b", spaced)
    if n_match:
        components["n_stage"] = n_match.group(0).upper()
    m_match = re.search(r"\bm\d+[a-z]?\b", spaced)
    if m_match:
        components["m_stage"] = m_match.group(0).upper()

    stage_match = re.search(r"\b(i|ii|iii|iv)[abc]?\b", spaced)
    if stage_match:
        components["stage_group"] = stage_match.group(0).upper()

    return components


def discover_images(root_path: Path, extensions: Sequence[str]) -> List[Path]:
    allowed = {ext.lower() for ext in extensions}
    return sorted(
        [
            path
            for path in root_path.rglob("*")
            if path.is_file() and path.suffix.lower() in allowed
        ]
    )


def sample_items(items: List[Any], count: Optional[int], seed: int) -> List[Any]:
    if count is None or count <= 0:
        return items
    if count >= len(items):
        return items
    rng = pd.Series(items).sample(n=count, random_state=seed)
    return list(rng.sort_index().values)


def load_manifests(paths: Iterable[str], logger: Optional[logging.Logger] = None) -> pd.DataFrame:
    frames = []
    for path_str in paths:
        path = Path(path_str)
        if not path.exists():
            raise FileNotFoundError(f"Manifest not found: {path}")
        frames.append(pd.read_csv(path))
    if not frames:
        raise ValueError("No manifest paths provided.")
    df = pd.concat(frames, ignore_index=True)
    if logger:
        logger.info("Loaded %d rows from %d manifest(s)", len(df), len(frames))
    return df


def save_manifest(df: pd.DataFrame, path: Path) -> None:
    ensure_dir(path.parent)
    df.to_csv(path, index=False)
