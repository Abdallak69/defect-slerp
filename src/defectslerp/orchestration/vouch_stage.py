"""Formal acknowledgement after ``relay`` (governance stamp on register-tail CI relay)."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from defectslerp.orchestration.relay_stage import resolve_relay_root


def resolve_vouch_root(cfg: dict[str, Any]) -> Path:
    """Directory for ``run_vouch.json`` (default: ``<output_root>/vouch``)."""
    vcfg = cfg.get("vouch") or {}
    output_root = Path(cfg.get("paths", {}).get("output_root", "outputs"))
    rel = str(vcfg.get("out_dir", "vouch")).strip() or "vouch"
    bp = Path(rel)
    return bp if bp.is_absolute() else output_root / bp


def _relay_manifest_path(cfg: dict[str, Any]) -> Path:
    rlcfg = cfg.get("relay") or {}
    name = str(rlcfg.get("manifest_filename", "run_relay.json")).strip() or "run_relay.json"
    return resolve_relay_root(cfg) / name


def run_vouch_stage(cfg: dict[str, Any]) -> dict[str, Any]:
    """Write ``run_vouch.json`` once ``run_relay.json`` records a register-tail CI-ready relay."""
    vcfg = cfg.get("vouch") or {}
    root = resolve_vouch_root(cfg)
    out_name = str(vcfg.get("manifest_filename", "run_vouch.json")).strip() or "run_vouch.json"
    out_path = root / out_name
    relay_path = _relay_manifest_path(cfg)

    if vcfg.get("dry_run", False):
        return {
            "dry_run": True,
            "manifest_path": out_path.as_posix(),
            "relay_manifest_path": relay_path.as_posix(),
        }

    if vcfg.get("require_relay_manifest", True) and not relay_path.is_file():
        raise FileNotFoundError(
            f"Missing {relay_path}. Run `make relay` first, or set `vouch.require_relay_manifest: false`."
        )

    relay_data: dict[str, Any] = {}
    if relay_path.is_file():
        try:
            raw = json.loads(relay_path.read_text(encoding="utf-8"))
            relay_data = raw if isinstance(raw, dict) else {}
        except (json.JSONDecodeError, OSError, TypeError):
            relay_data = {}

    expected_status = str(vcfg.get("expected_relay_status", "relayed")).strip() or "relayed"
    if vcfg.get("require_relay_status_match", True):
        if relay_data.get("status") != expected_status:
            raise RuntimeError(
                f"vouch.require_relay_status_match: run_relay.json must have status={expected_status!r}. "
                f"Got {relay_data.get('status')!r}. Re-run `make relay`."
            )

    if vcfg.get("require_register_ci_ready", True):
        if relay_data.get("register_ci_ready") is not True:
            raise RuntimeError(
                "vouch.require_register_ci_ready: run_relay.json must have register_ci_ready=true. "
                "Re-run `make relay` after a successful `make attest`."
            )

    output_root = Path(cfg.get("paths", {}).get("output_root", "outputs")).resolve()
    payload: dict[str, Any] = {
        "config_seed": cfg.get("seed"),
        "output_root": output_root.as_posix(),
        "pin_aggregate_sha256": relay_data.get("pin_aggregate_sha256"),
        "register_ci_ready": True,
        "relay_manifest_path": relay_path.resolve().as_posix(),
        "status": "vouched",
        "tier": (cfg.get("experiment") or {}).get("tier"),
        "vouched_at_utc": datetime.now(timezone.utc).isoformat(),
    }

    root.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")

    return {
        "dry_run": False,
        "manifest_path": out_path.as_posix(),
        "status": "vouched",
    }
