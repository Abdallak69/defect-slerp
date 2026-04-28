"""Run manifest utilities."""

from __future__ import annotations

import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def git_sha() -> str | None:
    """Return the current git SHA when available."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        )
    except Exception:
        return None
    return result.stdout.strip()


def build_manifest(config: dict[str, Any]) -> dict[str, Any]:
    """Build a reproducibility manifest for one run."""
    return {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "git_sha": git_sha(),
        "python": sys.version,
        "platform": platform.platform(),
        "config": config,
    }


def write_manifest(path: Path, config: dict[str, Any]) -> Path:
    """Write a manifest JSON file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(build_manifest(config), handle, indent=2, sort_keys=True)
    return path
