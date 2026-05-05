"""Re-verify warp artifacts match ``run_haul.json`` and write ``run_reeve.json``."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from defectslerp.orchestration.haul_stage import resolve_haul_root
from defectslerp.orchestration.warp_stage import compute_warp_catalog_fingerprint


def resolve_reeve_root(cfg: dict[str, Any]) -> Path:
    """Directory for ``run_reeve.json`` (default: ``<output_root>/reeve``)."""
    rcfg = cfg.get("reeve") or {}
    output_root = Path(cfg.get("paths", {}).get("output_root", "outputs"))
    rel = str(rcfg.get("out_dir", "reeve")).strip() or "reeve"
    bp = Path(rel)
    return bp if bp.is_absolute() else output_root / bp


def _haul_manifest_path(cfg: dict[str, Any]) -> Path:
    hcfg = cfg.get("haul") or {}
    name = str(hcfg.get("manifest_filename", "run_haul.json")).strip() or "run_haul.json"
    return resolve_haul_root(cfg) / name


def run_reeve_stage(cfg: dict[str, Any]) -> dict[str, Any]:
    """Confirm on-disk warp files still match ``run_haul.json``, then stamp reeved."""
    rcfg = cfg.get("reeve") or {}
    root = resolve_reeve_root(cfg)
    out_name = str(rcfg.get("manifest_filename", "run_reeve.json")).strip() or "run_reeve.json"
    out_path = root / out_name
    haul_path = _haul_manifest_path(cfg)

    if rcfg.get("dry_run", False):
        return {
            "dry_run": True,
            "haul_manifest_path": haul_path.as_posix(),
            "manifest_path": out_path.as_posix(),
        }

    if rcfg.get("require_haul_manifest", True) and not haul_path.is_file():
        raise FileNotFoundError(
            f"Missing {haul_path}. Run `make haul` first, or set `reeve.require_haul_manifest: false`."
        )

    haul_data: dict[str, Any] = {}
    if haul_path.is_file():
        try:
            raw = json.loads(haul_path.read_text(encoding="utf-8"))
            haul_data = raw if isinstance(raw, dict) else {}
        except (json.JSONDecodeError, OSError, TypeError):
            haul_data = {}

    if rcfg.get("require_haul_status_match", True):
        if haul_data.get("status") != "hauled":
            raise RuntimeError(
                "reeve.require_haul_status_match: run_haul.json must have status=hauled. "
                "Re-run `make haul`."
            )

    expected_agg = haul_data.get("aggregate_sha256")
    fresh_agg, files_out = compute_warp_catalog_fingerprint(cfg)

    if rcfg.get("verify_aggregate", True):
        if not isinstance(expected_agg, str) or len(expected_agg) != 64:
            raise RuntimeError(
                "reeve.verify_aggregate: run_haul.json is missing a valid aggregate_sha256. "
                "Re-run `make haul`."
            )
        if fresh_agg != expected_agg:
            raise RuntimeError(
                "reeve.verify_aggregate: warp files changed since haul "
                f"(haul had {expected_agg[:16]}…, disk now {fresh_agg[:16]}…). "
                "Re-run `make haul` or restore files."
            )

    if rcfg.get("verify_per_file_hashes", True):
        stored_files = haul_data.get("files")
        if not isinstance(stored_files, dict):
            raise RuntimeError(
                "reeve.verify_per_file_hashes: run_haul.json missing a valid files map. "
                "Re-run `make haul`."
            )
        for key, cur in files_out.items():
            prev = stored_files.get(key)
            if not isinstance(prev, dict):
                continue
            exp_h = prev.get("sha256")
            cur_h = cur.get("sha256")
            if exp_h is None and cur_h is None:
                continue
            if exp_h != cur_h:
                raise RuntimeError(
                    f"reeve.verify_per_file_hashes: mismatch for {key!r} (haul vs disk). "
                    "Re-run `make haul` or restore the file."
                )

    payload: dict[str, Any] = {
        "config_seed": cfg.get("seed"),
        "haul_aggregate_sha256": expected_agg if isinstance(expected_agg, str) else fresh_agg,
        "haul_manifest_path": haul_path.resolve().as_posix(),
        "recomputed_aggregate_sha256": fresh_agg,
        "reeved_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "reeved",
        "tier": (cfg.get("experiment") or {}).get("tier"),
        "verify_aggregate": bool(rcfg.get("verify_aggregate", True)),
        "verify_per_file_hashes": bool(rcfg.get("verify_per_file_hashes", True)),
    }

    root.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")

    return {
        "dry_run": False,
        "manifest_path": out_path.as_posix(),
        "status": "reeved",
    }
