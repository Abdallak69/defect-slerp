"""Terminal pipeline completion stamp (after ``witness``)."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from defectslerp.orchestration.witness_stage import resolve_witness_root


def resolve_finish_root(cfg: dict[str, Any]) -> Path:
    """Directory for ``run_finish.json`` (default: ``<output_root>/finish``)."""
    fcfg = cfg.get("finish") or {}
    output_root = Path(cfg.get("paths", {}).get("output_root", "outputs"))
    rel = str(fcfg.get("out_dir", "finish")).strip() or "finish"
    bp = Path(rel)
    return bp if bp.is_absolute() else output_root / bp


def _witness_manifest_path(cfg: dict[str, Any]) -> Path:
    wcfg = cfg.get("witness") or {}
    name = str(wcfg.get("manifest_filename", "run_witness.json")).strip() or "run_witness.json"
    return resolve_witness_root(cfg) / name


def run_finish_stage(cfg: dict[str, Any]) -> dict[str, Any]:
    """Write ``run_finish.json`` when witness (and optional bundle check) meets policy."""
    fcfg = cfg.get("finish") or {}
    root = resolve_finish_root(cfg)
    out_name = str(fcfg.get("manifest_filename", "run_finish.json")).strip() or "run_finish.json"
    out_path = root / out_name
    witness_path = _witness_manifest_path(cfg)

    if fcfg.get("dry_run", False):
        return {
            "dry_run": True,
            "manifest_path": out_path.as_posix(),
            "witness_manifest_path": witness_path.as_posix(),
        }

    if fcfg.get("require_witness_manifest", True) and not witness_path.is_file():
        raise FileNotFoundError(
            f"Missing {witness_path}. Run `make witness` first, or set "
            "`finish.require_witness_manifest: false`."
        )

    witness_data: dict[str, Any] = {}
    if witness_path.is_file():
        try:
            raw = json.loads(witness_path.read_text(encoding="utf-8"))
            witness_data = raw if isinstance(raw, dict) else {}
        except (json.JSONDecodeError, OSError, TypeError):
            witness_data = {}

    if fcfg.get("require_bundle_verified", True):
        verified = witness_data.get("bundle_sha256_verified")
        if verified is not True:
            raise RuntimeError(
                "finish.require_bundle_verified: witness must record bundle_sha256_verified=true. "
                "Re-run `make witness` with a valid handoff bundle, or set "
                "`finish.require_bundle_verified: false` / `witness.verify_handoff_bundle: false`."
            )

    payload: dict[str, Any] = {
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "complete",
        "config_seed": cfg.get("seed"),
        "tier": (cfg.get("experiment") or {}).get("tier"),
        "witness_manifest_path": witness_path.as_posix() if witness_path.is_file() else None,
        "bundle_sha256_verified": witness_data.get("bundle_sha256_verified"),
        "handoff_dest_dir": witness_data.get("handoff_dest_dir"),
    }

    root.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")

    return {
        "dry_run": False,
        "manifest_path": out_path.as_posix(),
        "status": "complete",
    }
