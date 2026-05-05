"""SHA-256 moor for ``enroll`` artifacts (manifest + ratified-tail JSONL)."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from defectslerp.orchestration.enroll_stage import (
    compute_enroll_catalog_fingerprint,
    enroll_jsonl_path,
    enroll_run_manifest_path,
)


def resolve_moor_root(cfg: dict[str, Any]) -> Path:
    """Directory for ``run_moor.json`` (default: ``<output_root>/moor``)."""
    mcfg = cfg.get("moor") or {}
    output_root = Path(cfg.get("paths", {}).get("output_root", "outputs"))
    rel = str(mcfg.get("out_dir", "moor")).strip() or "moor"
    bp = Path(rel)
    return bp if bp.is_absolute() else output_root / bp


def run_moor_stage(cfg: dict[str, Any]) -> dict[str, Any]:
    """Write ``run_moor.json`` with per-file SHA-256 and aggregate over enroll outputs."""
    mcfg = cfg.get("moor") or {}
    root = resolve_moor_root(cfg)
    out_name = str(mcfg.get("manifest_filename", "run_moor.json")).strip() or "run_moor.json"
    out_path = root / out_name
    enl_man = enroll_run_manifest_path(cfg)
    enl_jl = enroll_jsonl_path(cfg)

    targets: dict[str, Path] = {
        "enroll_manifest": enl_man,
        "enroll_jsonl": enl_jl,
    }

    if mcfg.get("dry_run", False):
        return {
            "dry_run": True,
            "manifest_path": out_path.as_posix(),
            "targets": {k: p.as_posix() for k, p in targets.items()},
        }

    if mcfg.get("require_enroll_manifest", True) and not enl_man.is_file():
        raise FileNotFoundError(
            f"Missing {enl_man}. Run `make enroll` first, or set `moor.require_enroll_manifest: false`."
        )

    enl_data: dict[str, Any] = {}
    if enl_man.is_file():
        try:
            raw = json.loads(enl_man.read_text(encoding="utf-8"))
            enl_data = raw if isinstance(raw, dict) else {}
        except (json.JSONDecodeError, OSError, TypeError):
            enl_data = {}

    if mcfg.get("require_line_appended", True) and enl_data.get("line_appended") is not True:
        raise RuntimeError(
            "moor.require_line_appended: run_enroll.json must have line_appended=true. "
            "Re-run `make enroll`."
        )

    if mcfg.get("require_enroll_jsonl", True) and not enl_jl.is_file():
        raise FileNotFoundError(
            f"Missing {enl_jl}. Run `make enroll` first, or set `moor.require_enroll_jsonl: false`."
        )

    if mcfg.get("require_jsonl_nonempty", True) and enl_jl.is_file() and enl_jl.stat().st_size == 0:
        raise RuntimeError(
            f"moor.require_jsonl_nonempty: {enl_jl} is empty. Re-run `make enroll`."
        )

    aggregate, files_out = compute_enroll_catalog_fingerprint(cfg)

    payload: dict[str, Any] = {
        "aggregate_sha256": aggregate,
        "files": files_out,
        "moored_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "moored",
    }

    root.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")

    return {
        "aggregate_sha256": aggregate,
        "dry_run": False,
        "manifest_path": out_path.as_posix(),
        "status": "moored",
    }
