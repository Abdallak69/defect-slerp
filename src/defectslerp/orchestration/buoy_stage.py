"""CI-oriented buoy of docked enroll-tail state (after ``dock``)."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from defectslerp.orchestration.dock_stage import resolve_dock_root


def resolve_buoy_root(cfg: dict[str, Any]) -> Path:
    """Directory for ``run_buoy.json`` (default: ``<output_root>/buoy``)."""
    bcfg = cfg.get("buoy") or {}
    output_root = Path(cfg.get("paths", {}).get("output_root", "outputs"))
    rel = str(bcfg.get("out_dir", "buoy")).strip() or "buoy"
    bp = Path(rel)
    return bp if bp.is_absolute() else output_root / bp


def _dock_manifest_path(cfg: dict[str, Any]) -> Path:
    dcfg = cfg.get("dock") or {}
    name = str(dcfg.get("manifest_filename", "run_dock.json")).strip() or "run_dock.json"
    return resolve_dock_root(cfg) / name


def run_buoy_stage(cfg: dict[str, Any]) -> dict[str, Any]:
    """Write ``run_buoy.json`` summarizing a successful ``dock`` for CI parsers."""
    bcfg = cfg.get("buoy") or {}
    root = resolve_buoy_root(cfg)
    out_name = str(bcfg.get("manifest_filename", "run_buoy.json")).strip() or "run_buoy.json"
    out_path = root / out_name
    dock_path = _dock_manifest_path(cfg)

    if bcfg.get("dry_run", False):
        return {
            "dock_manifest_path": dock_path.as_posix(),
            "dry_run": True,
            "manifest_path": out_path.as_posix(),
        }

    if bcfg.get("require_dock_manifest", True) and not dock_path.is_file():
        raise FileNotFoundError(
            f"Missing {dock_path}. Run `make dock` first, or set `buoy.require_dock_manifest: false`."
        )

    dock_data: dict[str, Any] = {}
    if dock_path.is_file():
        try:
            raw = json.loads(dock_path.read_text(encoding="utf-8"))
            dock_data = raw if isinstance(raw, dict) else {}
        except (json.JSONDecodeError, OSError, TypeError):
            dock_data = {}

    expected = str(bcfg.get("expected_dock_status", "docked")).strip() or "docked"
    if bcfg.get("require_dock_status_match", True):
        if dock_data.get("status") != expected:
            raise RuntimeError(
                f"buoy.require_dock_status_match: run_dock.json must have status={expected!r}. "
                f"Got {dock_data.get('status')!r}. Re-run `make dock`."
            )

    payload: dict[str, Any] = {
        "buoyed_at_utc": datetime.now(timezone.utc).isoformat(),
        "config_seed": cfg.get("seed"),
        "dock_manifest_path": dock_path.resolve().as_posix(),
        "enroll_tail_ci_ready": True,
        "expected_dock_status": expected,
        "moor_aggregate_sha256": dock_data.get("moor_aggregate_sha256"),
        "recomputed_aggregate_sha256": dock_data.get("recomputed_aggregate_sha256"),
        "status": "buoyed",
        "tier": (cfg.get("experiment") or {}).get("tier"),
    }

    root.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")

    return {
        "dry_run": False,
        "enroll_tail_ci_ready": True,
        "manifest_path": out_path.as_posix(),
        "status": "buoyed",
    }
