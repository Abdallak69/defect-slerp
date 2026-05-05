"""Re-verify enroll artifacts match ``run_moor.json`` and write ``run_dock.json``."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from defectslerp.orchestration.enroll_stage import compute_enroll_catalog_fingerprint
from defectslerp.orchestration.moor_stage import resolve_moor_root


def resolve_dock_root(cfg: dict[str, Any]) -> Path:
    """Directory for ``run_dock.json`` (default: ``<output_root>/dock``)."""
    dcfg = cfg.get("dock") or {}
    output_root = Path(cfg.get("paths", {}).get("output_root", "outputs"))
    rel = str(dcfg.get("out_dir", "dock")).strip() or "dock"
    bp = Path(rel)
    return bp if bp.is_absolute() else output_root / bp


def _moor_manifest_path(cfg: dict[str, Any]) -> Path:
    mcfg = cfg.get("moor") or {}
    name = str(mcfg.get("manifest_filename", "run_moor.json")).strip() or "run_moor.json"
    return resolve_moor_root(cfg) / name


def run_dock_stage(cfg: dict[str, Any]) -> dict[str, Any]:
    """Confirm on-disk enroll files still match ``run_moor.json``, then stamp docked."""
    dcfg = cfg.get("dock") or {}
    root = resolve_dock_root(cfg)
    out_name = str(dcfg.get("manifest_filename", "run_dock.json")).strip() or "run_dock.json"
    out_path = root / out_name
    moor_path = _moor_manifest_path(cfg)

    if dcfg.get("dry_run", False):
        return {
            "dry_run": True,
            "manifest_path": out_path.as_posix(),
            "moor_manifest_path": moor_path.as_posix(),
        }

    if dcfg.get("require_moor_manifest", True) and not moor_path.is_file():
        raise FileNotFoundError(
            f"Missing {moor_path}. Run `make moor` first, or set `dock.require_moor_manifest: false`."
        )

    moor_data: dict[str, Any] = {}
    if moor_path.is_file():
        try:
            raw = json.loads(moor_path.read_text(encoding="utf-8"))
            moor_data = raw if isinstance(raw, dict) else {}
        except (json.JSONDecodeError, OSError, TypeError):
            moor_data = {}

    if dcfg.get("require_moor_status_match", True):
        if moor_data.get("status") != "moored":
            raise RuntimeError(
                "dock.require_moor_status_match: run_moor.json must have status=moored. "
                "Re-run `make moor`."
            )

    expected_agg = moor_data.get("aggregate_sha256")
    fresh_agg, files_out = compute_enroll_catalog_fingerprint(cfg)

    if dcfg.get("verify_aggregate", True):
        if not isinstance(expected_agg, str) or len(expected_agg) != 64:
            raise RuntimeError(
                "dock.verify_aggregate: run_moor.json is missing a valid aggregate_sha256. "
                "Re-run `make moor`."
            )
        if fresh_agg != expected_agg:
            raise RuntimeError(
                "dock.verify_aggregate: enroll files changed since moor "
                f"(moor had {expected_agg[:16]}…, disk now {fresh_agg[:16]}…). "
                "Re-run `make moor` or restore files."
            )

    if dcfg.get("verify_per_file_hashes", True):
        stored_files = moor_data.get("files")
        if not isinstance(stored_files, dict):
            raise RuntimeError(
                "dock.verify_per_file_hashes: run_moor.json missing a valid files map. "
                "Re-run `make moor`."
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
                    f"dock.verify_per_file_hashes: mismatch for {key!r} (moor vs disk). "
                    "Re-run `make moor` or restore the file."
                )

    payload: dict[str, Any] = {
        "config_seed": cfg.get("seed"),
        "docked_at_utc": datetime.now(timezone.utc).isoformat(),
        "moor_aggregate_sha256": expected_agg if isinstance(expected_agg, str) else fresh_agg,
        "moor_manifest_path": moor_path.resolve().as_posix(),
        "recomputed_aggregate_sha256": fresh_agg,
        "status": "docked",
        "tier": (cfg.get("experiment") or {}).get("tier"),
        "verify_aggregate": bool(dcfg.get("verify_aggregate", True)),
        "verify_per_file_hashes": bool(dcfg.get("verify_per_file_hashes", True)),
    }

    root.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")

    return {
        "dry_run": False,
        "manifest_path": out_path.as_posix(),
        "status": "docked",
    }
