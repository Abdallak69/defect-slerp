"""Append-only catalog after ``certify`` (full tail pipeline registered for audit)."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from defectslerp.orchestration.certify_stage import resolve_certify_root


def resolve_register_root(cfg: dict[str, Any]) -> Path:
    """Directory for ``run_register.json`` and the certified-runs JSONL (default: ``<output_root>/register``)."""
    rcfg = cfg.get("register") or {}
    output_root = Path(cfg.get("paths", {}).get("output_root", "outputs"))
    rel = str(rcfg.get("out_dir", "register")).strip() or "register"
    bp = Path(rel)
    return bp if bp.is_absolute() else output_root / bp


def _certify_manifest_path(cfg: dict[str, Any]) -> Path:
    ccfg = cfg.get("certify") or {}
    name = str(ccfg.get("manifest_filename", "run_certify.json")).strip() or "run_certify.json"
    return resolve_certify_root(cfg) / name


def run_register_stage(cfg: dict[str, Any]) -> dict[str, Any]:
    """Append one JSON line to the certified-runs JSONL and write ``run_register.json``."""
    rcfg = cfg.get("register") or {}
    root = resolve_register_root(cfg)
    man_name = str(rcfg.get("manifest_filename", "run_register.json")).strip() or "run_register.json"
    out_path = root / man_name
    jsonl_name = str(rcfg.get("jsonl_filename", "certified_runs.jsonl")).strip() or "certified_runs.jsonl"
    jsonl_path = root / jsonl_name
    certify_path = _certify_manifest_path(cfg)

    if rcfg.get("dry_run", False):
        return {
            "certify_manifest_path": certify_path.as_posix(),
            "dry_run": True,
            "jsonl_path": jsonl_path.as_posix(),
            "manifest_path": out_path.as_posix(),
        }

    if rcfg.get("require_certify_manifest", True) and not certify_path.is_file():
        raise FileNotFoundError(
            f"Missing {certify_path}. Run `make certify` first, or set "
            "`register.require_certify_manifest: false`."
        )

    certify_data: dict[str, Any] = {}
    if certify_path.is_file():
        try:
            raw = json.loads(certify_path.read_text(encoding="utf-8"))
            certify_data = raw if isinstance(raw, dict) else {}
        except (json.JSONDecodeError, OSError, TypeError):
            certify_data = {}

    expected = str(rcfg.get("expected_certify_status", "certified")).strip() or "certified"
    if rcfg.get("require_certify_status_match", True):
        if certify_data.get("status") != expected:
            raise RuntimeError(
                f"register.require_certify_status_match: run_certify.json must have status={expected!r}. "
                f"Got {certify_data.get('status')!r}. Re-run `make certify`."
            )

    registered_at = datetime.now(timezone.utc).isoformat()
    output_root = Path(cfg.get("paths", {}).get("output_root", "outputs")).resolve()

    line_obj: dict[str, Any] = {
        "ack_manifest_path": certify_data.get("ack_manifest_path"),
        "certify_manifest_path": certify_path.resolve().as_posix(),
        "config_seed": cfg.get("seed"),
        "digest_aggregate_sha256": certify_data.get("digest_aggregate_sha256"),
        "emit_manifest_path": certify_data.get("emit_manifest_path"),
        "output_root": output_root.as_posix(),
        "registered_at_utc": registered_at,
        "tier": (cfg.get("experiment") or {}).get("tier"),
    }

    root.mkdir(parents=True, exist_ok=True)
    with jsonl_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(line_obj, sort_keys=True) + "\n")

    payload: dict[str, Any] = {
        "certify_manifest_path": certify_path.resolve().as_posix(),
        "jsonl_path": jsonl_path.as_posix(),
        "line_appended": True,
        "manifest_path": out_path.as_posix(),
        "registered_at_utc": registered_at,
    }
    out_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")

    return {
        "dry_run": False,
        "jsonl_path": jsonl_path.as_posix(),
        "manifest_path": out_path.as_posix(),
        "registered_at_utc": registered_at,
    }
