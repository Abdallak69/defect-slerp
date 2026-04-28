"""Append-only pipeline receipt after ``gate`` (seal digest + gate outcome)."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from defectslerp.orchestration.gate_stage import resolve_gate_root
from defectslerp.orchestration.seal_stage import resolve_seal_root


def resolve_receipt_file(cfg: dict[str, Any]) -> Path:
    """Path to the JSONL receipt log (default: ``<output_root>/receipt/runs.jsonl``)."""
    rcfg = cfg.get("receipt") or {}
    output_root = Path(cfg.get("paths", {}).get("output_root", "outputs"))
    rel_dir = str(rcfg.get("out_dir", "receipt")).strip() or "receipt"
    name = str(rcfg.get("file", "runs.jsonl")).strip() or "runs.jsonl"
    dr = Path(rel_dir)
    base = dr if dr.is_absolute() else output_root / dr
    return base / name


def _gate_manifest_path(cfg: dict[str, Any]) -> Path:
    gcfg = cfg.get("gate") or {}
    name = str(gcfg.get("manifest_filename", "run_gate.json")).strip() or "run_gate.json"
    return resolve_gate_root(cfg) / name


def _seal_manifest_path(cfg: dict[str, Any]) -> Path:
    scfg = cfg.get("seal") or {}
    name = str(scfg.get("manifest_filename", "run_seal.json")).strip() or "run_seal.json"
    return resolve_seal_root(cfg) / name


def run_receipt_stage(cfg: dict[str, Any]) -> dict[str, Any]:
    """Append one JSON line with seal and gate metadata (requires passing gate by default)."""
    rcfg = cfg.get("receipt") or {}
    out_path = resolve_receipt_file(cfg)

    if rcfg.get("dry_run", False):
        return {
            "dry_run": True,
            "receipt_path": out_path.as_posix(),
        }

    gate_path = _gate_manifest_path(cfg)
    seal_path = _seal_manifest_path(cfg)

    if rcfg.get("require_gate_manifest", True) and not gate_path.is_file():
        raise FileNotFoundError(
            f"Missing {gate_path}. Run `make gate` first, or set `receipt.require_gate_manifest: false`."
        )

    if rcfg.get("require_seal_manifest", True) and not seal_path.is_file():
        raise FileNotFoundError(
            f"Missing {seal_path}. Run `make seal` first, or set `receipt.require_seal_manifest: false`."
        )

    gate_pass: bool | None = None
    if gate_path.is_file():
        try:
            gd = json.loads(gate_path.read_text(encoding="utf-8"))
            gate_pass = bool(gd.get("pass")) if "pass" in gd else None
        except (json.JSONDecodeError, OSError, TypeError):
            gate_pass = None

    if rcfg.get("require_gate_pass", True):
        if gate_pass is not True:
            raise RuntimeError(
                "Gate did not pass; refusing to append receipt. Fix handoff checks or set "
                "`receipt.require_gate_pass: false` (not recommended for release-quality runs)."
            )

    seal_bundle: str | None = None
    export_dest: str | None = None
    n_sealed: int | None = None
    if seal_path.is_file():
        try:
            sd = json.loads(seal_path.read_text(encoding="utf-8"))
            b = sd.get("bundle_sha256")
            seal_bundle = str(b) if isinstance(b, str) else None
            ed = sd.get("export_dest")
            export_dest = str(ed) if isinstance(ed, str) else None
            n_sealed = int(sd["n_files"]) if isinstance(sd.get("n_files"), int) else None
        except (json.JSONDecodeError, OSError, TypeError, ValueError):
            pass

    record: dict[str, Any] = {
        "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
        "config_seed": cfg.get("seed"),
        "tier": (cfg.get("experiment") or {}).get("tier"),
        "gate_pass": gate_pass,
        "gate_manifest_path": gate_path.as_posix() if gate_path.is_file() else None,
        "seal_bundle_sha256": seal_bundle,
        "seal_manifest_path": seal_path.as_posix() if seal_path.is_file() else None,
        "export_dest": export_dest,
        "n_sealed_files": n_sealed,
    }

    label = str(rcfg.get("label") or "").strip()
    if label:
        record["label"] = label

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, sort_keys=True) + "\n")

    return {
        "dry_run": False,
        "receipt_path": out_path.as_posix(),
        "record_keys": sorted(record.keys()),
    }
