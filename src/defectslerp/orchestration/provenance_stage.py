"""Capture interpreter and dependency metadata for reproducibility."""

from __future__ import annotations

import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def resolve_provenance_root(cfg: dict[str, Any]) -> Path:
    """Directory for ``run_provenance.json`` (default: ``<output_root>/provenance``)."""
    pcfg = cfg.get("provenance") or {}
    output_root = Path(cfg.get("paths", {}).get("output_root", "outputs"))
    rel = str(pcfg.get("out_dir", "provenance")).strip() or "provenance"
    bp = Path(rel)
    return bp if bp.is_absolute() else output_root / bp


def _pip_freeze(max_lines: int) -> tuple[list[str] | None, bool]:
    """Return ``(lines, truncated)``; ``(None, False)`` when skipped or pip failed."""
    if max_lines <= 0:
        return None, False
    try:
        proc = subprocess.run(
            [sys.executable, "-m", "pip", "freeze"],
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None, False
    if proc.returncode != 0:
        return None, False
    raw = [ln.strip() for ln in (proc.stdout or "").splitlines() if ln.strip()]
    truncated = len(raw) > max_lines
    return raw[:max_lines], truncated


def _torch_version() -> str | None:
    try:
        import torch

        return str(torch.__version__)
    except Exception:
        return None


def run_provenance_stage(cfg: dict[str, Any]) -> dict[str, Any]:
    """Write ``run_provenance.json`` with Python/platform and optional ``pip freeze`` excerpt."""
    pcfg = cfg.get("provenance") or {}
    root = resolve_provenance_root(cfg)
    out_path = root / "run_provenance.json"

    if pcfg.get("dry_run", False):
        return {"dry_run": True, "manifest_path": out_path.as_posix()}

    max_lines = int(pcfg.get("pip_freeze_max_lines", 200))
    freeze, truncated = _pip_freeze(max_lines)
    record_torch = bool(pcfg.get("record_torch", True))

    payload: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "python_executable": sys.executable,
        "python_version": sys.version,
        "platform": platform.platform(),
        "pip_freeze": freeze,
        "pip_freeze_max_lines": max_lines,
        "pip_freeze_truncated": truncated,
        "torch_version": _torch_version() if record_torch else None,
    }

    root.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")

    return {
        "dry_run": False,
        "manifest_path": out_path.as_posix(),
        "pip_freeze_lines": len(freeze or []),
    }
