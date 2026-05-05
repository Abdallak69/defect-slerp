"""CI-oriented relay of attested register-tail state (after ``attest``)."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from defectslerp.orchestration.attest_stage import resolve_attest_root


def resolve_relay_root(cfg: dict[str, Any]) -> Path:
    """Directory for ``run_relay.json`` (default: ``<output_root>/relay``)."""
    rlcfg = cfg.get("relay") or {}
    output_root = Path(cfg.get("paths", {}).get("output_root", "outputs"))
    rel = str(rlcfg.get("out_dir", "relay")).strip() or "relay"
    bp = Path(rel)
    return bp if bp.is_absolute() else output_root / bp


def _attest_manifest_path(cfg: dict[str, Any]) -> Path:
    acfg = cfg.get("attest") or {}
    name = str(acfg.get("manifest_filename", "run_attest.json")).strip() or "run_attest.json"
    return resolve_attest_root(cfg) / name


def run_relay_stage(cfg: dict[str, Any]) -> dict[str, Any]:
    """Write ``run_relay.json`` summarizing a successful ``attest`` for CI parsers."""
    rlcfg = cfg.get("relay") or {}
    root = resolve_relay_root(cfg)
    out_name = str(rlcfg.get("manifest_filename", "run_relay.json")).strip() or "run_relay.json"
    out_path = root / out_name
    attest_path = _attest_manifest_path(cfg)

    if rlcfg.get("dry_run", False):
        return {
            "attest_manifest_path": attest_path.as_posix(),
            "dry_run": True,
            "manifest_path": out_path.as_posix(),
        }

    if rlcfg.get("require_attest_manifest", True) and not attest_path.is_file():
        raise FileNotFoundError(
            f"Missing {attest_path}. Run `make attest` first, or set `relay.require_attest_manifest: false`."
        )

    attest_data: dict[str, Any] = {}
    if attest_path.is_file():
        try:
            raw = json.loads(attest_path.read_text(encoding="utf-8"))
            attest_data = raw if isinstance(raw, dict) else {}
        except (json.JSONDecodeError, OSError, TypeError):
            attest_data = {}

    expected = str(rlcfg.get("expected_attest_status", "attested")).strip() or "attested"
    if rlcfg.get("require_attest_status_match", True):
        if attest_data.get("status") != expected:
            raise RuntimeError(
                f"relay.require_attest_status_match: run_attest.json must have status={expected!r}. "
                f"Got {attest_data.get('status')!r}. Re-run `make attest`."
            )

    payload: dict[str, Any] = {
        "attest_manifest_path": attest_path.resolve().as_posix(),
        "config_seed": cfg.get("seed"),
        "expected_attest_status": expected,
        "pin_aggregate_sha256": attest_data.get("pin_aggregate_sha256"),
        "register_ci_ready": True,
        "relayed_at_utc": datetime.now(timezone.utc).isoformat(),
        "recomputed_aggregate_sha256": attest_data.get("recomputed_aggregate_sha256"),
        "status": "relayed",
        "tier": (cfg.get("experiment") or {}).get("tier"),
    }

    root.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")

    return {
        "dry_run": False,
        "manifest_path": out_path.as_posix(),
        "register_ci_ready": True,
        "status": "relayed",
    }
