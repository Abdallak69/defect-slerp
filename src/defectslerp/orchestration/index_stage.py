"""Append-only run index after ``finish`` (machine-readable catalog line per run)."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from defectslerp.orchestration.finish_stage import resolve_finish_root


def resolve_index_root(cfg: dict[str, Any]) -> Path:
    """Directory for ``run_index.json`` and ``runs_index.jsonl`` (default: ``<output_root>/index``)."""
    icfg = cfg.get("index") or {}
    output_root = Path(cfg.get("paths", {}).get("output_root", "outputs"))
    rel = str(icfg.get("out_dir", "index")).strip() or "index"
    bp = Path(rel)
    return bp if bp.is_absolute() else output_root / bp


def _finish_manifest_path(cfg: dict[str, Any]) -> Path:
    fcfg = cfg.get("finish") or {}
    name = str(fcfg.get("manifest_filename", "run_finish.json")).strip() or "run_finish.json"
    return resolve_finish_root(cfg) / name


def run_index_stage(cfg: dict[str, Any]) -> dict[str, Any]:
    """Append one JSON line to ``runs_index.jsonl`` and write ``run_index.json``."""
    icfg = cfg.get("index") or {}
    root = resolve_index_root(cfg)
    man_name = str(icfg.get("manifest_filename", "run_index.json")).strip() or "run_index.json"
    out_path = root / man_name
    jsonl_name = str(icfg.get("jsonl_filename", "runs_index.jsonl")).strip() or "runs_index.jsonl"
    jsonl_path = root / jsonl_name
    finish_path = _finish_manifest_path(cfg)

    if icfg.get("dry_run", False):
        return {
            "dry_run": True,
            "manifest_path": out_path.as_posix(),
            "finish_manifest_path": finish_path.as_posix(),
            "jsonl_path": jsonl_path.as_posix(),
        }

    if icfg.get("require_finish_manifest", True) and not finish_path.is_file():
        raise FileNotFoundError(
            f"Missing {finish_path}. Run `make finish` first, or set "
            "`index.require_finish_manifest: false`."
        )

    finish_data: dict[str, Any] = {}
    if finish_path.is_file():
        try:
            raw = json.loads(finish_path.read_text(encoding="utf-8"))
            finish_data = raw if isinstance(raw, dict) else {}
        except (json.JSONDecodeError, OSError, TypeError):
            finish_data = {}

    if icfg.get("require_finish_complete", True):
        if finish_data.get("status") != "complete":
            raise RuntimeError(
                "index.require_finish_complete: finish manifest must have status=complete. "
                "Run `make finish` successfully, or set `index.require_finish_complete: false`."
            )

    indexed_at = datetime.now(timezone.utc).isoformat()
    output_root = Path(cfg.get("paths", {}).get("output_root", "outputs")).resolve()

    line_obj: dict[str, Any] = {
        "indexed_at_utc": indexed_at,
        "output_root": output_root.as_posix(),
        "finish_manifest_path": finish_path.resolve().as_posix(),
        "config_seed": cfg.get("seed"),
        "tier": (cfg.get("experiment") or {}).get("tier"),
        "finish_completed_at_utc": finish_data.get("completed_at_utc"),
        "witness_manifest_path": finish_data.get("witness_manifest_path"),
        "bundle_sha256_verified": finish_data.get("bundle_sha256_verified"),
    }

    root.mkdir(parents=True, exist_ok=True)
    with jsonl_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(line_obj, sort_keys=True) + "\n")

    payload: dict[str, Any] = {
        "indexed_at_utc": indexed_at,
        "manifest_path": out_path.as_posix(),
        "jsonl_path": jsonl_path.as_posix(),
        "finish_manifest_path": finish_path.resolve().as_posix(),
        "line_appended": True,
    }
    out_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")

    return {
        "dry_run": False,
        "manifest_path": out_path.as_posix(),
        "jsonl_path": jsonl_path.as_posix(),
        "indexed_at_utc": indexed_at,
    }
