"""Append-only run ledger (after release) for experiment provenance."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from defectslerp.orchestration.release_stage import resolve_release_root


def resolve_ledger_file(cfg: dict[str, Any]) -> Path:
    """Path to the JSONL ledger file (default: ``<output_root>/ledger/runs.jsonl``)."""
    lcfg = cfg.get("ledger") or {}
    output_root = Path(cfg.get("paths", {}).get("output_root", "outputs"))
    rel_dir = str(lcfg.get("out_dir", "ledger")).strip() or "ledger"
    name = str(lcfg.get("file", "runs.jsonl")).strip() or "runs.jsonl"
    dr = Path(rel_dir)
    base = dr if dr.is_absolute() else output_root / dr
    return base / name


def run_ledger_stage(cfg: dict[str, Any]) -> dict[str, Any]:
    """Append one JSON object to the ledger file (typically after ``release``)."""
    lcfg = cfg.get("ledger") or {}
    out_path = resolve_ledger_file(cfg)
    require_release = bool(lcfg.get("require_release", True))

    if lcfg.get("dry_run", False):
        return {
            "dry_run": True,
            "ledger_path": out_path.as_posix(),
        }

    release_manifest = resolve_release_root(cfg) / "release_manifest.json"
    if require_release and not release_manifest.is_file():
        raise FileNotFoundError(
            f"Missing {release_manifest}. Run `make release` first, or set "
            "`ledger.require_release: false` to record partial metadata."
        )

    record: dict[str, Any] = {
        "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
        "config_seed": cfg.get("seed"),
        "tier": (cfg.get("experiment") or {}).get("tier"),
    }

    if release_manifest.is_file():
        rm = json.loads(release_manifest.read_text(encoding="utf-8"))
        record["sha256"] = rm.get("sha256")
        record["zip_path"] = rm.get("zip_path")
        record["zip_bytes"] = rm.get("zip_bytes")
        record["git_revision"] = rm.get("git_revision")

    label = str(lcfg.get("label") or "").strip()
    if label:
        record["label"] = label

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, sort_keys=True) + "\n")

    return {
        "dry_run": False,
        "ledger_path": out_path.as_posix(),
        "record_keys": sorted(record.keys()),
    }
