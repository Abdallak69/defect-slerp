"""Re-verify tail fingerprints against ``run_digest.json`` and write ``run_lock.json``."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from defectslerp.orchestration.digest_stage import compute_tail_fingerprint, resolve_digest_root


def resolve_lock_root(cfg: dict[str, Any]) -> Path:
    """Directory for ``run_lock.json`` (default: ``<output_root>/lock``)."""
    lcfg = cfg.get("lock") or {}
    output_root = Path(cfg.get("paths", {}).get("output_root", "outputs"))
    rel = str(lcfg.get("out_dir", "lock")).strip() or "lock"
    bp = Path(rel)
    return bp if bp.is_absolute() else output_root / bp


def _digest_manifest_path(cfg: dict[str, Any]) -> Path:
    dcfg = cfg.get("digest") or {}
    name = str(dcfg.get("manifest_filename", "run_digest.json")).strip() or "run_digest.json"
    return resolve_digest_root(cfg) / name


def run_lock_stage(cfg: dict[str, Any]) -> dict[str, Any]:
    """Confirm on-disk tail files still match the last ``digest`` record, then stamp lock."""
    lcfg = cfg.get("lock") or {}
    root = resolve_lock_root(cfg)
    out_name = str(lcfg.get("manifest_filename", "run_lock.json")).strip() or "run_lock.json"
    out_path = root / out_name
    digest_path = _digest_manifest_path(cfg)

    if lcfg.get("dry_run", False):
        return {
            "dry_run": True,
            "manifest_path": out_path.as_posix(),
            "digest_manifest_path": digest_path.as_posix(),
        }

    if lcfg.get("require_digest_manifest", True) and not digest_path.is_file():
        raise FileNotFoundError(
            f"Missing {digest_path}. Run `make digest` first, or set "
            "`lock.require_digest_manifest: false`."
        )

    digest_data: dict[str, Any] = {}
    if digest_path.is_file():
        try:
            raw = json.loads(digest_path.read_text(encoding="utf-8"))
            digest_data = raw if isinstance(raw, dict) else {}
        except (json.JSONDecodeError, OSError, TypeError):
            digest_data = {}

    expected_agg = digest_data.get("aggregate_sha256")
    fresh_agg, files_out, _missing = compute_tail_fingerprint(cfg)

    if lcfg.get("verify_aggregate", True):
        if not isinstance(expected_agg, str) or len(expected_agg) != 64:
            raise RuntimeError(
                "lock.verify_aggregate: run_digest.json is missing a valid aggregate_sha256. "
                "Re-run `make digest`."
            )
        if fresh_agg != expected_agg:
            raise RuntimeError(
                "lock.verify_aggregate: tail files changed since digest "
                f"(digest had {expected_agg[:16]}…, disk now {fresh_agg[:16]}…). "
                "Re-run `make digest` or restore files."
            )

    if lcfg.get("verify_per_file_hashes", True):
        stored_files = digest_data.get("files")
        if not isinstance(stored_files, dict):
            raise RuntimeError(
                "lock.verify_per_file_hashes: run_digest.json missing a valid files map. "
                "Re-run `make digest`."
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
                    f"lock.verify_per_file_hashes: mismatch for {key!r} "
                    f"(digest vs disk). Re-run `make digest` or restore the file."
                )

    payload: dict[str, Any] = {
        "config_seed": cfg.get("seed"),
        "digest_aggregate_sha256": expected_agg if isinstance(expected_agg, str) else fresh_agg,
        "digest_manifest_path": digest_path.resolve().as_posix(),
        "locked_at_utc": datetime.now(timezone.utc).isoformat(),
        "recomputed_aggregate_sha256": fresh_agg,
        "status": "locked",
        "tier": (cfg.get("experiment") or {}).get("tier"),
        "verify_aggregate": bool(lcfg.get("verify_aggregate", True)),
        "verify_per_file_hashes": bool(lcfg.get("verify_per_file_hashes", True)),
    }

    root.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")

    return {
        "dry_run": False,
        "manifest_path": out_path.as_posix(),
        "status": "locked",
    }
