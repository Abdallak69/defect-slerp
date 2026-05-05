"""Certification stamp after ``cleat`` (records that enroll-tail cleat was verified)."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from defectslerp.orchestration.cleat_stage import resolve_cleat_root


def resolve_belay_root(cfg: dict[str, Any]) -> Path:
    """Directory for ``run_belay.json`` (default: ``<output_root>/belay``)."""
    bcfg = cfg.get("belay") or {}
    output_root = Path(cfg.get("paths", {}).get("output_root", "outputs"))
    rel = str(bcfg.get("out_dir", "belay")).strip() or "belay"
    bp = Path(rel)
    return bp if bp.is_absolute() else output_root / bp


def _cleat_manifest_path(cfg: dict[str, Any]) -> Path:
    ccfg = cfg.get("cleat") or {}
    name = str(ccfg.get("manifest_filename", "run_cleat.json")).strip() or "run_cleat.json"
    return resolve_cleat_root(cfg) / name


def run_belay_stage(cfg: dict[str, Any]) -> dict[str, Any]:
    """Write ``run_belay.json`` after confirming ``run_cleat.json`` is present and valid."""
    bcfg = cfg.get("belay") or {}
    root = resolve_belay_root(cfg)
    out_name = str(bcfg.get("manifest_filename", "run_belay.json")).strip() or "run_belay.json"
    out_path = root / out_name
    cleat_path = _cleat_manifest_path(cfg)

    if bcfg.get("dry_run", False):
        return {
            "cleat_manifest_path": cleat_path.as_posix(),
            "dry_run": True,
            "manifest_path": out_path.as_posix(),
        }

    if bcfg.get("require_cleat_manifest", True) and not cleat_path.is_file():
        raise FileNotFoundError(
            f"Missing {cleat_path}. Run `make cleat` first, or set `belay.require_cleat_manifest: false`."
        )

    cleat_data: dict[str, Any] = {}
    if cleat_path.is_file():
        try:
            raw = json.loads(cleat_path.read_text(encoding="utf-8"))
            cleat_data = raw if isinstance(raw, dict) else {}
        except (json.JSONDecodeError, OSError, TypeError):
            cleat_data = {}

    expected = str(bcfg.get("expected_cleat_status", "cleated")).strip() or "cleated"
    if bcfg.get("require_cleat_status_match", True):
        if cleat_data.get("status") != expected:
            raise RuntimeError(
                f"belay.require_cleat_status_match: run_cleat.json must have status={expected!r}. "
                f"Got {cleat_data.get('status')!r}. Re-run `make cleat`."
            )

    if bcfg.get("require_enroll_tail_ci_ready", True):
        if cleat_data.get("enroll_tail_ci_ready") is not True:
            raise RuntimeError(
                "belay.require_enroll_tail_ci_ready: run_cleat.json must have enroll_tail_ci_ready=true. "
                "Re-run `make cleat` after a successful `make buoy`."
            )

    payload: dict[str, Any] = {
        "belayed_at_utc": datetime.now(timezone.utc).isoformat(),
        "buoy_manifest_path": cleat_data.get("buoy_manifest_path"),
        "cleat_manifest_path": cleat_path.resolve().as_posix(),
        "config_seed": cfg.get("seed"),
        "enroll_tail_ci_ready": True,
        "moor_aggregate_sha256": cleat_data.get("moor_aggregate_sha256"),
        "output_root": cleat_data.get("output_root"),
        "status": "belayed",
        "tier": (cfg.get("experiment") or {}).get("tier"),
    }

    root.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")

    return {
        "dry_run": False,
        "manifest_path": out_path.as_posix(),
        "status": "belayed",
    }
