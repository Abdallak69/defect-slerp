"""SHA-256 pin for ``register`` artifacts (manifest + certified-runs JSONL)."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from defectslerp.orchestration.register_stage import resolve_register_root


def resolve_pin_root(cfg: dict[str, Any]) -> Path:
    """Directory for ``run_pin.json`` (default: ``<output_root>/pin``)."""
    pcfg = cfg.get("pin") or {}
    output_root = Path(cfg.get("paths", {}).get("output_root", "outputs"))
    rel = str(pcfg.get("out_dir", "pin")).strip() or "pin"
    bp = Path(rel)
    return bp if bp.is_absolute() else output_root / bp


def _sha256_file(path: Path, chunk: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            block = fh.read(chunk)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def _register_manifest_path(cfg: dict[str, Any]) -> Path:
    rcfg = cfg.get("register") or {}
    name = str(rcfg.get("manifest_filename", "run_register.json")).strip() or "run_register.json"
    return resolve_register_root(cfg) / name


def _register_jsonl_path(cfg: dict[str, Any]) -> Path:
    rcfg = cfg.get("register") or {}
    name = str(rcfg.get("jsonl_filename", "certified_runs.jsonl")).strip() or "certified_runs.jsonl"
    return resolve_register_root(cfg) / name


def compute_register_pin_fingerprint(cfg: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    """SHA-256 per register artifact and aggregate (same canonicalization as ``run_pin_stage``)."""
    targets: dict[str, Path] = {
        "register_manifest": _register_manifest_path(cfg),
        "register_jsonl": _register_jsonl_path(cfg),
    }
    files_out: dict[str, Any] = {}
    for key, path in targets.items():
        if path.is_file():
            files_out[key] = {
                "path": path.resolve().as_posix(),
                "sha256": _sha256_file(path),
                "present": True,
            }
        else:
            files_out[key] = {
                "path": path.as_posix(),
                "sha256": None,
                "present": False,
            }
    canon = "".join(
        f"{k}={files_out[k]['sha256']}\n" for k in sorted(files_out) if files_out[k]["sha256"]
    )
    aggregate = hashlib.sha256(canon.encode("utf-8")).hexdigest()
    return aggregate, files_out


def run_pin_stage(cfg: dict[str, Any]) -> dict[str, Any]:
    """Write ``run_pin.json`` with per-file SHA-256 and aggregate over register outputs."""
    pcfg = cfg.get("pin") or {}
    root = resolve_pin_root(cfg)
    out_name = str(pcfg.get("manifest_filename", "run_pin.json")).strip() or "run_pin.json"
    out_path = root / out_name
    reg_man = _register_manifest_path(cfg)
    reg_jl = _register_jsonl_path(cfg)

    targets: dict[str, Path] = {
        "register_manifest": reg_man,
        "register_jsonl": reg_jl,
    }

    if pcfg.get("dry_run", False):
        return {
            "dry_run": True,
            "manifest_path": out_path.as_posix(),
            "targets": {k: p.as_posix() for k, p in targets.items()},
        }

    if pcfg.get("require_register_manifest", True) and not reg_man.is_file():
        raise FileNotFoundError(
            f"Missing {reg_man}. Run `make register` first, or set "
            "`pin.require_register_manifest: false`."
        )

    reg_data: dict[str, Any] = {}
    if reg_man.is_file():
        try:
            raw = json.loads(reg_man.read_text(encoding="utf-8"))
            reg_data = raw if isinstance(raw, dict) else {}
        except (json.JSONDecodeError, OSError, TypeError):
            reg_data = {}

    if pcfg.get("require_line_appended", True) and reg_data.get("line_appended") is not True:
        raise RuntimeError(
            "pin.require_line_appended: run_register.json must have line_appended=true. "
            "Re-run `make register`."
        )

    if pcfg.get("require_register_jsonl", True) and not reg_jl.is_file():
        raise FileNotFoundError(
            f"Missing {reg_jl}. Run `make register` first, or set `pin.require_register_jsonl: false`."
        )

    if pcfg.get("require_jsonl_nonempty", True) and reg_jl.is_file() and reg_jl.stat().st_size == 0:
        raise RuntimeError(
            f"pin.require_jsonl_nonempty: {reg_jl} is empty. Re-run `make register`."
        )

    aggregate, files_out = compute_register_pin_fingerprint(cfg)

    payload: dict[str, Any] = {
        "aggregate_sha256": aggregate,
        "files": files_out,
        "pinned_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "pinned",
    }

    root.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")

    return {
        "aggregate_sha256": aggregate,
        "dry_run": False,
        "manifest_path": out_path.as_posix(),
        "status": "pinned",
    }
