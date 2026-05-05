"""CI-oriented run emission after ``lock`` (stable summary of verified tail state)."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from defectslerp.orchestration.lock_stage import resolve_lock_root


def resolve_emit_root(cfg: dict[str, Any]) -> Path:
    """Directory for ``run_emit.json`` (default: ``<output_root>/emit``)."""
    ecfg = cfg.get("emit") or {}
    output_root = Path(cfg.get("paths", {}).get("output_root", "outputs"))
    rel = str(ecfg.get("out_dir", "emit")).strip() or "emit"
    bp = Path(rel)
    return bp if bp.is_absolute() else output_root / bp


def _lock_manifest_path(cfg: dict[str, Any]) -> Path:
    lcfg = cfg.get("lock") or {}
    name = str(lcfg.get("manifest_filename", "run_lock.json")).strip() or "run_lock.json"
    return resolve_lock_root(cfg) / name


def run_emit_stage(cfg: dict[str, Any]) -> dict[str, Any]:
    """Write ``run_emit.json`` summarizing a successful ``lock`` for CI parsers."""
    ecfg = cfg.get("emit") or {}
    root = resolve_emit_root(cfg)
    out_name = str(ecfg.get("manifest_filename", "run_emit.json")).strip() or "run_emit.json"
    out_path = root / out_name
    lock_path = _lock_manifest_path(cfg)

    if ecfg.get("dry_run", False):
        return {
            "dry_run": True,
            "lock_manifest_path": lock_path.as_posix(),
            "manifest_path": out_path.as_posix(),
        }

    if ecfg.get("require_lock_manifest", True) and not lock_path.is_file():
        raise FileNotFoundError(
            f"Missing {lock_path}. Run `make lock` first, or set "
            "`emit.require_lock_manifest: false`."
        )

    lock_data: dict[str, Any] = {}
    if lock_path.is_file():
        try:
            raw = json.loads(lock_path.read_text(encoding="utf-8"))
            lock_data = raw if isinstance(raw, dict) else {}
        except (json.JSONDecodeError, OSError, TypeError):
            lock_data = {}

    expected = str(ecfg.get("expected_lock_status", "locked")).strip() or "locked"
    if ecfg.get("require_lock_status_match", True):
        if lock_data.get("status") != expected:
            raise RuntimeError(
                f"emit.require_lock_status_match: run_lock.json must have status={expected!r}. "
                f"Got {lock_data.get('status')!r}. Re-run `make lock`."
            )

    payload: dict[str, Any] = {
        "ci_ready": True,
        "config_seed": cfg.get("seed"),
        "digest_aggregate_sha256": lock_data.get("digest_aggregate_sha256"),
        "digest_manifest_path": lock_data.get("digest_manifest_path"),
        "emitted_at_utc": datetime.now(timezone.utc).isoformat(),
        "expected_lock_status": expected,
        "lock_manifest_path": lock_path.resolve().as_posix(),
        "recomputed_aggregate_sha256": lock_data.get("recomputed_aggregate_sha256"),
        "status": "emitted",
        "tier": (cfg.get("experiment") or {}).get("tier"),
    }

    root.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")

    return {
        "ci_ready": True,
        "dry_run": False,
        "manifest_path": out_path.as_posix(),
        "status": "emitted",
    }
