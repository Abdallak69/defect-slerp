"""Re-verify register artifacts match ``run_pin.json`` and write ``run_attest.json``."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from defectslerp.orchestration.pin_stage import compute_register_pin_fingerprint, resolve_pin_root


def resolve_attest_root(cfg: dict[str, Any]) -> Path:
    """Directory for ``run_attest.json`` (default: ``<output_root>/attest``)."""
    acfg = cfg.get("attest") or {}
    output_root = Path(cfg.get("paths", {}).get("output_root", "outputs"))
    rel = str(acfg.get("out_dir", "attest")).strip() or "attest"
    bp = Path(rel)
    return bp if bp.is_absolute() else output_root / bp


def _pin_manifest_path(cfg: dict[str, Any]) -> Path:
    pcfg = cfg.get("pin") or {}
    name = str(pcfg.get("manifest_filename", "run_pin.json")).strip() or "run_pin.json"
    return resolve_pin_root(cfg) / name


def run_attest_stage(cfg: dict[str, Any]) -> dict[str, Any]:
    """Confirm on-disk register files still match ``run_pin.json``, then stamp attested."""
    acfg = cfg.get("attest") or {}
    root = resolve_attest_root(cfg)
    out_name = str(acfg.get("manifest_filename", "run_attest.json")).strip() or "run_attest.json"
    out_path = root / out_name
    pin_path = _pin_manifest_path(cfg)

    if acfg.get("dry_run", False):
        return {
            "dry_run": True,
            "manifest_path": out_path.as_posix(),
            "pin_manifest_path": pin_path.as_posix(),
        }

    if acfg.get("require_pin_manifest", True) and not pin_path.is_file():
        raise FileNotFoundError(
            f"Missing {pin_path}. Run `make pin` first, or set `attest.require_pin_manifest: false`."
        )

    pin_data: dict[str, Any] = {}
    if pin_path.is_file():
        try:
            raw = json.loads(pin_path.read_text(encoding="utf-8"))
            pin_data = raw if isinstance(raw, dict) else {}
        except (json.JSONDecodeError, OSError, TypeError):
            pin_data = {}

    if acfg.get("require_pin_status_match", True):
        if pin_data.get("status") != "pinned":
            raise RuntimeError(
                "attest.require_pin_status_match: run_pin.json must have status=pinned. "
                "Re-run `make pin`."
            )

    expected_agg = pin_data.get("aggregate_sha256")
    fresh_agg, files_out = compute_register_pin_fingerprint(cfg)

    if acfg.get("verify_aggregate", True):
        if not isinstance(expected_agg, str) or len(expected_agg) != 64:
            raise RuntimeError(
                "attest.verify_aggregate: run_pin.json is missing a valid aggregate_sha256. "
                "Re-run `make pin`."
            )
        if fresh_agg != expected_agg:
            raise RuntimeError(
                "attest.verify_aggregate: register files changed since pin "
                f"(pin had {expected_agg[:16]}…, disk now {fresh_agg[:16]}…). "
                "Re-run `make pin` or restore files."
            )

    if acfg.get("verify_per_file_hashes", True):
        stored_files = pin_data.get("files")
        if not isinstance(stored_files, dict):
            raise RuntimeError(
                "attest.verify_per_file_hashes: run_pin.json missing a valid files map. "
                "Re-run `make pin`."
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
                    f"attest.verify_per_file_hashes: mismatch for {key!r} (pin vs disk). "
                    "Re-run `make pin` or restore the file."
                )

    payload: dict[str, Any] = {
        "attested_at_utc": datetime.now(timezone.utc).isoformat(),
        "config_seed": cfg.get("seed"),
        "pin_aggregate_sha256": expected_agg if isinstance(expected_agg, str) else fresh_agg,
        "pin_manifest_path": pin_path.resolve().as_posix(),
        "recomputed_aggregate_sha256": fresh_agg,
        "status": "attested",
        "tier": (cfg.get("experiment") or {}).get("tier"),
        "verify_aggregate": bool(acfg.get("verify_aggregate", True)),
        "verify_per_file_hashes": bool(acfg.get("verify_per_file_hashes", True)),
    }

    root.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")

    return {
        "dry_run": False,
        "manifest_path": out_path.as_posix(),
        "status": "attested",
    }
