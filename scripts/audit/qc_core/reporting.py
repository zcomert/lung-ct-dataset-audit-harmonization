"""Excel reporting utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Dict

import pandas as pd


def _sanitize_sheet_name(name: str) -> str:
    cleaned = "".join(ch for ch in name if ch not in "\\/:*?[]")
    return cleaned[:31] if len(cleaned) > 31 else cleaned


def write_excel_report(tables: Dict[str, pd.DataFrame], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with pd.ExcelWriter(path, engine="openpyxl") as writer:
            for sheet_name, df in tables.items():
                name = _sanitize_sheet_name(sheet_name)
                df.to_excel(writer, sheet_name=name, index=False)
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "openpyxl is required for Excel output. Install with pip install openpyxl."
        ) from exc
    return path
