"""Formal acknowledgement after ``emit`` (governance stamp on CI-ready emit)."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from defectslerp.orchestration.emit_stage import resolve_emit_root


def resolve_ack_root(cfg: dict[str, Any]) -> Path:
    """Directory for ``run_ack.json`` (default: ``<output_root>/ack``)."""
    acfg = cfg.get("ack") or {}
    output_root = Path(cfg.get("paths", {}).get("output_root", "outputs"))
    rel = str(acfg.get("out_dir", "ack")).strip() or "ack"
    bp = Path(rel)
    return bp if bp.is_absolute() else output_root / bp


def _emit_manifest_path(cfg: dict[str, Any]) -> Path:
    ecfg = cfg.get("emit") or {}
    name = str(ecfg.get("manifest_filename", "run_emit.json")).strip() or "run_emit.json"
    return resolve_emit_root(cfg) / name


def run_ack_stage(cfg: dict[str, Any]) -> dict[str, Any]:
    """Write ``run_ack.json`` once ``run_emit.json`` records a CI-ready emitted run."""
    acfg = cfg.get("ack") or {}
    root = resolve_ack_root(cfg)
    out_name = str(acfg.get("manifest_filename", "run_ack.json")).strip() or "run_ack.json"
    out_path = root / out_name
    emit_path = _emit_manifest_path(cfg)

    if acfg.get("dry_run", False):
        return {
            "dry_run": True,
            "emit_manifest_path": emit_path.as_posix(),
            "manifest_path": out_path.as_posix(),
        }

    if acfg.get("require_emit_manifest", True) and not emit_path.is_file():
        raise FileNotFoundError(
            f"Missing {emit_path}. Run `make emit` first, or set "
            "`ack.require_emit_manifest: false`."
        )

    emit_data: dict[str, Any] = {}
    if emit_path.is_file():
        try:
            raw = json.loads(emit_path.read_text(encoding="utf-8"))
            emit_data = raw if isinstance(raw, dict) else {}
        except (json.JSONDecodeError, OSError, TypeError):
            emit_data = {}

    expected_status = str(acfg.get("expected_emit_status", "emitted")).strip() or "emitted"
    if acfg.get("require_emit_status_match", True):
        if emit_data.get("status") != expected_status:
            raise RuntimeError(
                f"ack.require_emit_status_match: run_emit.json must have status={expected_status!r}. "
                f"Got {emit_data.get('status')!r}. Re-run `make emit`."
            )

    if acfg.get("require_ci_ready", True):
        if emit_data.get("ci_ready") is not True:
            raise RuntimeError(
                "ack.require_ci_ready: run_emit.json must have ci_ready=true. "
                "Re-run `make emit` after a successful `make lock`."
            )

    output_root = Path(cfg.get("paths", {}).get("output_root", "outputs")).resolve()
    payload: dict[str, Any] = {
        "acknowledged_at_utc": datetime.now(timezone.utc).isoformat(),
        "ci_ready": True,
        "config_seed": cfg.get("seed"),
        "digest_aggregate_sha256": emit_data.get("digest_aggregate_sha256"),
        "emit_manifest_path": emit_path.resolve().as_posix(),
        "output_root": output_root.as_posix(),
        "status": "acknowledged",
        "tier": (cfg.get("experiment") or {}).get("tier"),
    }

    root.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")

    return {
        "dry_run": False,
        "manifest_path": out_path.as_posix(),
        "status": "acknowledged",
    }
