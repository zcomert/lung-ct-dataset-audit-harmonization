"""Run metadata helpers."""

from __future__ import annotations

import platform
import sys
import time
from importlib import metadata
from typing import Any, Dict, Iterable, Optional


def _package_version(name: str) -> Optional[str]:
    try:
        return metadata.version(name)
    except Exception:
        return None


def collect_metadata(
    params: Dict[str, Any],
    outputs: Dict[str, Any],
    start_time: float,
    end_time: float,
    packages: Optional[Iterable[str]] = None,
) -> Dict[str, Any]:
    if packages is None:
        packages = [
            "numpy",
            "pandas",
            "opencv-python",
            "scipy",
            "scikit-learn",
            "scikit-posthocs",
            "pingouin",
            "timm",
            "torch",
            "seaborn",
            "openpyxl",
        ]

    package_versions = {name: _package_version(name) for name in packages}

    return {
        "start_time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(start_time)),
        "end_time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(end_time)),
        "duration_seconds": float(end_time - start_time),
        "platform": {
            "system": platform.system(),
            "release": platform.release(),
            "version": platform.version(),
            "machine": platform.machine(),
            "processor": platform.processor(),
        },
        "python": {
            "version": sys.version,
            "executable": sys.executable,
        },
        "packages": package_versions,
        "params": params,
        "outputs": outputs,
    }
