"""Formal acknowledgement after ``buoy`` (governance stamp on enroll-tail CI buoy)."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from defectslerp.orchestration.buoy_stage import resolve_buoy_root


def resolve_cleat_root(cfg: dict[str, Any]) -> Path:
    """Directory for ``run_cleat.json`` (default: ``<output_root>/cleat``)."""
    ccfg = cfg.get("cleat") or {}
    output_root = Path(cfg.get("paths", {}).get("output_root", "outputs"))
    rel = str(ccfg.get("out_dir", "cleat")).strip() or "cleat"
    bp = Path(rel)
    return bp if bp.is_absolute() else output_root / bp


def _buoy_manifest_path(cfg: dict[str, Any]) -> Path:
    bcfg = cfg.get("buoy") or {}
    name = str(bcfg.get("manifest_filename", "run_buoy.json")).strip() or "run_buoy.json"
    return resolve_buoy_root(cfg) / name


def run_cleat_stage(cfg: dict[str, Any]) -> dict[str, Any]:
    """Write ``run_cleat.json`` once ``run_buoy.json`` records an enroll-tail CI-ready buoy."""
    ccfg = cfg.get("cleat") or {}
    root = resolve_cleat_root(cfg)
    out_name = str(ccfg.get("manifest_filename", "run_cleat.json")).strip() or "run_cleat.json"
    out_path = root / out_name
    buoy_path = _buoy_manifest_path(cfg)

    if ccfg.get("dry_run", False):
        return {
            "buoy_manifest_path": buoy_path.as_posix(),
            "dry_run": True,
            "manifest_path": out_path.as_posix(),
        }

    if ccfg.get("require_buoy_manifest", True) and not buoy_path.is_file():
        raise FileNotFoundError(
            f"Missing {buoy_path}. Run `make buoy` first, or set `cleat.require_buoy_manifest: false`."
        )

    buoy_data: dict[str, Any] = {}
    if buoy_path.is_file():
        try:
            raw = json.loads(buoy_path.read_text(encoding="utf-8"))
            buoy_data = raw if isinstance(raw, dict) else {}
        except (json.JSONDecodeError, OSError, TypeError):
            buoy_data = {}

    expected_status = str(ccfg.get("expected_buoy_status", "buoyed")).strip() or "buoyed"
    if ccfg.get("require_buoy_status_match", True):
        if buoy_data.get("status") != expected_status:
            raise RuntimeError(
                f"cleat.require_buoy_status_match: run_buoy.json must have status={expected_status!r}. "
                f"Got {buoy_data.get('status')!r}. Re-run `make buoy`."
            )

    if ccfg.get("require_enroll_tail_ci_ready", True):
        if buoy_data.get("enroll_tail_ci_ready") is not True:
            raise RuntimeError(
                "cleat.require_enroll_tail_ci_ready: run_buoy.json must have enroll_tail_ci_ready=true. "
                "Re-run `make buoy` after a successful `make dock`."
            )

    output_root = Path(cfg.get("paths", {}).get("output_root", "outputs")).resolve()
    payload: dict[str, Any] = {
        "buoy_manifest_path": buoy_path.resolve().as_posix(),
        "cleated_at_utc": datetime.now(timezone.utc).isoformat(),
        "config_seed": cfg.get("seed"),
        "enroll_tail_ci_ready": True,
        "moor_aggregate_sha256": buoy_data.get("moor_aggregate_sha256"),
        "output_root": output_root.as_posix(),
        "status": "cleated",
        "tier": (cfg.get("experiment") or {}).get("tier"),
    }

    root.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")

    return {
        "dry_run": False,
        "manifest_path": out_path.as_posix(),
        "status": "cleated",
    }
