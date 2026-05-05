"""Certification stamp after ``ack`` (records that governance ack was verified)."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from defectslerp.orchestration.ack_stage import resolve_ack_root


def resolve_certify_root(cfg: dict[str, Any]) -> Path:
    """Directory for ``run_certify.json`` (default: ``<output_root>/certify``)."""
    ccfg = cfg.get("certify") or {}
    output_root = Path(cfg.get("paths", {}).get("output_root", "outputs"))
    rel = str(ccfg.get("out_dir", "certify")).strip() or "certify"
    bp = Path(rel)
    return bp if bp.is_absolute() else output_root / bp


def _ack_manifest_path(cfg: dict[str, Any]) -> Path:
    acfg = cfg.get("ack") or {}
    name = str(acfg.get("manifest_filename", "run_ack.json")).strip() or "run_ack.json"
    return resolve_ack_root(cfg) / name


def run_certify_stage(cfg: dict[str, Any]) -> dict[str, Any]:
    """Write ``run_certify.json`` after confirming ``run_ack.json`` is present and valid."""
    ccfg = cfg.get("certify") or {}
    root = resolve_certify_root(cfg)
    out_name = str(ccfg.get("manifest_filename", "run_certify.json")).strip() or "run_certify.json"
    out_path = root / out_name
    ack_path = _ack_manifest_path(cfg)

    if ccfg.get("dry_run", False):
        return {
            "ack_manifest_path": ack_path.as_posix(),
            "dry_run": True,
            "manifest_path": out_path.as_posix(),
        }

    if ccfg.get("require_ack_manifest", True) and not ack_path.is_file():
        raise FileNotFoundError(
            f"Missing {ack_path}. Run `make ack` first, or set "
            "`certify.require_ack_manifest: false`."
        )

    ack_data: dict[str, Any] = {}
    if ack_path.is_file():
        try:
            raw = json.loads(ack_path.read_text(encoding="utf-8"))
            ack_data = raw if isinstance(raw, dict) else {}
        except (json.JSONDecodeError, OSError, TypeError):
            ack_data = {}

    expected = str(ccfg.get("expected_ack_status", "acknowledged")).strip() or "acknowledged"
    if ccfg.get("require_ack_status_match", True):
        if ack_data.get("status") != expected:
            raise RuntimeError(
                f"certify.require_ack_status_match: run_ack.json must have status={expected!r}. "
                f"Got {ack_data.get('status')!r}. Re-run `make ack`."
            )

    if ccfg.get("require_ci_ready", True):
        if ack_data.get("ci_ready") is not True:
            raise RuntimeError(
                "certify.require_ci_ready: run_ack.json must have ci_ready=true. Re-run `make ack`."
            )

    payload: dict[str, Any] = {
        "ack_manifest_path": ack_path.resolve().as_posix(),
        "certified_at_utc": datetime.now(timezone.utc).isoformat(),
        "config_seed": cfg.get("seed"),
        "digest_aggregate_sha256": ack_data.get("digest_aggregate_sha256"),
        "emit_manifest_path": ack_data.get("emit_manifest_path"),
        "output_root": ack_data.get("output_root"),
        "status": "certified",
        "tier": (cfg.get("experiment") or {}).get("tier"),
    }

    root.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")

    return {
        "dry_run": False,
        "manifest_path": out_path.as_posix(),
        "status": "certified",
    }
