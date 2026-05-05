"""Certification stamp after ``vouch`` (records that register-tail vouch was verified)."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from defectslerp.orchestration.vouch_stage import resolve_vouch_root


def resolve_ratify_root(cfg: dict[str, Any]) -> Path:
    """Directory for ``run_ratify.json`` (default: ``<output_root>/ratify``)."""
    rcfg = cfg.get("ratify") or {}
    output_root = Path(cfg.get("paths", {}).get("output_root", "outputs"))
    rel = str(rcfg.get("out_dir", "ratify")).strip() or "ratify"
    bp = Path(rel)
    return bp if bp.is_absolute() else output_root / bp


def _vouch_manifest_path(cfg: dict[str, Any]) -> Path:
    vcfg = cfg.get("vouch") or {}
    name = str(vcfg.get("manifest_filename", "run_vouch.json")).strip() or "run_vouch.json"
    return resolve_vouch_root(cfg) / name


def run_ratify_stage(cfg: dict[str, Any]) -> dict[str, Any]:
    """Write ``run_ratify.json`` after confirming ``run_vouch.json`` is present and valid."""
    rcfg = cfg.get("ratify") or {}
    root = resolve_ratify_root(cfg)
    out_name = str(rcfg.get("manifest_filename", "run_ratify.json")).strip() or "run_ratify.json"
    out_path = root / out_name
    vouch_path = _vouch_manifest_path(cfg)

    if rcfg.get("dry_run", False):
        return {
            "dry_run": True,
            "manifest_path": out_path.as_posix(),
            "vouch_manifest_path": vouch_path.as_posix(),
        }

    if rcfg.get("require_vouch_manifest", True) and not vouch_path.is_file():
        raise FileNotFoundError(
            f"Missing {vouch_path}. Run `make vouch` first, or set `ratify.require_vouch_manifest: false`."
        )

    vouch_data: dict[str, Any] = {}
    if vouch_path.is_file():
        try:
            raw = json.loads(vouch_path.read_text(encoding="utf-8"))
            vouch_data = raw if isinstance(raw, dict) else {}
        except (json.JSONDecodeError, OSError, TypeError):
            vouch_data = {}

    expected = str(rcfg.get("expected_vouch_status", "vouched")).strip() or "vouched"
    if rcfg.get("require_vouch_status_match", True):
        if vouch_data.get("status") != expected:
            raise RuntimeError(
                f"ratify.require_vouch_status_match: run_vouch.json must have status={expected!r}. "
                f"Got {vouch_data.get('status')!r}. Re-run `make vouch`."
            )

    if rcfg.get("require_register_ci_ready", True):
        if vouch_data.get("register_ci_ready") is not True:
            raise RuntimeError(
                "ratify.require_register_ci_ready: run_vouch.json must have register_ci_ready=true. "
                "Re-run `make vouch` after a successful `make relay`."
            )

    payload: dict[str, Any] = {
        "config_seed": cfg.get("seed"),
        "output_root": vouch_data.get("output_root"),
        "pin_aggregate_sha256": vouch_data.get("pin_aggregate_sha256"),
        "ratified_at_utc": datetime.now(timezone.utc).isoformat(),
        "register_ci_ready": True,
        "relay_manifest_path": vouch_data.get("relay_manifest_path"),
        "status": "ratified",
        "tier": (cfg.get("experiment") or {}).get("tier"),
        "vouch_manifest_path": vouch_path.resolve().as_posix(),
    }

    root.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")

    return {
        "dry_run": False,
        "manifest_path": out_path.as_posix(),
        "status": "ratified",
    }
