"""SHA-256 fingerprint for ``warp`` artifacts (manifest + belayed-tail JSONL)."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from defectslerp.orchestration.warp_stage import (
    compute_warp_catalog_fingerprint,
    warp_jsonl_path,
    warp_run_manifest_path,
)


def resolve_haul_root(cfg: dict[str, Any]) -> Path:
    """Directory for ``run_haul.json`` (default: ``<output_root>/haul``)."""
    hcfg = cfg.get("haul") or {}
    output_root = Path(cfg.get("paths", {}).get("output_root", "outputs"))
    rel = str(hcfg.get("out_dir", "haul")).strip() or "haul"
    bp = Path(rel)
    return bp if bp.is_absolute() else output_root / bp


def run_haul_stage(cfg: dict[str, Any]) -> dict[str, Any]:
    """Write ``run_haul.json`` with per-file SHA-256 and aggregate over warp outputs."""
    hcfg = cfg.get("haul") or {}
    root = resolve_haul_root(cfg)
    out_name = str(hcfg.get("manifest_filename", "run_haul.json")).strip() or "run_haul.json"
    out_path = root / out_name
    war_man = warp_run_manifest_path(cfg)
    war_jl = warp_jsonl_path(cfg)

    targets: dict[str, Path] = {
        "warp_jsonl": war_jl,
        "warp_manifest": war_man,
    }

    if hcfg.get("dry_run", False):
        return {
            "dry_run": True,
            "manifest_path": out_path.as_posix(),
            "targets": {k: p.as_posix() for k, p in targets.items()},
        }

    if hcfg.get("require_warp_manifest", True) and not war_man.is_file():
        raise FileNotFoundError(
            f"Missing {war_man}. Run `make warp` first, or set `haul.require_warp_manifest: false`."
        )

    war_data: dict[str, Any] = {}
    if war_man.is_file():
        try:
            raw = json.loads(war_man.read_text(encoding="utf-8"))
            war_data = raw if isinstance(raw, dict) else {}
        except (json.JSONDecodeError, OSError, TypeError):
            war_data = {}

    if hcfg.get("require_line_appended", True) and war_data.get("line_appended") is not True:
        raise RuntimeError(
            "haul.require_line_appended: run_warp.json must have line_appended=true. "
            "Re-run `make warp`."
        )

    if hcfg.get("require_warp_jsonl", True) and not war_jl.is_file():
        raise FileNotFoundError(
            f"Missing {war_jl}. Run `make warp` first, or set `haul.require_warp_jsonl: false`."
        )

    if hcfg.get("require_jsonl_nonempty", True) and war_jl.is_file() and war_jl.stat().st_size == 0:
        raise RuntimeError(
            f"haul.require_jsonl_nonempty: {war_jl} is empty. Re-run `make warp`."
        )

    aggregate, files_out = compute_warp_catalog_fingerprint(cfg)

    payload: dict[str, Any] = {
        "aggregate_sha256": aggregate,
        "files": files_out,
        "hauled_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "hauled",
    }

    root.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")

    return {
        "aggregate_sha256": aggregate,
        "dry_run": False,
        "manifest_path": out_path.as_posix(),
        "status": "hauled",
    }
