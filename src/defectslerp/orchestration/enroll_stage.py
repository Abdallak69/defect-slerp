"""Append-only catalog after ``ratify`` (register-tail ratification recorded for audit)."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from defectslerp.orchestration.ratify_stage import resolve_ratify_root


def resolve_enroll_root(cfg: dict[str, Any]) -> Path:
    """Directory for ``run_enroll.json`` and ratified-tail JSONL (default: ``<output_root>/enroll``)."""
    ecfg = cfg.get("enroll") or {}
    output_root = Path(cfg.get("paths", {}).get("output_root", "outputs"))
    rel = str(ecfg.get("out_dir", "enroll")).strip() or "enroll"
    bp = Path(rel)
    return bp if bp.is_absolute() else output_root / bp


def _ratify_manifest_path(cfg: dict[str, Any]) -> Path:
    ratify_cfg = cfg.get("ratify") or {}
    name = str(ratify_cfg.get("manifest_filename", "run_ratify.json")).strip() or "run_ratify.json"
    return resolve_ratify_root(cfg) / name


def enroll_run_manifest_path(cfg: dict[str, Any]) -> Path:
    ecfg = cfg.get("enroll") or {}
    man_name = str(ecfg.get("manifest_filename", "run_enroll.json")).strip() or "run_enroll.json"
    return resolve_enroll_root(cfg) / man_name


def enroll_jsonl_path(cfg: dict[str, Any]) -> Path:
    ecfg = cfg.get("enroll") or {}
    jsonl_name = str(ecfg.get("jsonl_filename", "ratified_tail_runs.jsonl")).strip() or "ratified_tail_runs.jsonl"
    return resolve_enroll_root(cfg) / jsonl_name


def _sha256_file(path: Path, chunk: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            block = fh.read(chunk)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def compute_enroll_catalog_fingerprint(cfg: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    """SHA-256 per enroll artifact and aggregate (same canonicalization as ``run_moor_stage``)."""
    targets: dict[str, Path] = {
        "enroll_jsonl": enroll_jsonl_path(cfg),
        "enroll_manifest": enroll_run_manifest_path(cfg),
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


def run_enroll_stage(cfg: dict[str, Any]) -> dict[str, Any]:
    """Append one JSON line for a ratified register-tail run and write ``run_enroll.json``."""
    ecfg = cfg.get("enroll") or {}
    root = resolve_enroll_root(cfg)
    out_path = enroll_run_manifest_path(cfg)
    jsonl_path = enroll_jsonl_path(cfg)
    ratify_path = _ratify_manifest_path(cfg)

    if ecfg.get("dry_run", False):
        return {
            "dry_run": True,
            "jsonl_path": jsonl_path.as_posix(),
            "manifest_path": out_path.as_posix(),
            "ratify_manifest_path": ratify_path.as_posix(),
        }

    if ecfg.get("require_ratify_manifest", True) and not ratify_path.is_file():
        raise FileNotFoundError(
            f"Missing {ratify_path}. Run `make ratify` first, or set `enroll.require_ratify_manifest: false`."
        )

    ratify_data: dict[str, Any] = {}
    if ratify_path.is_file():
        try:
            raw = json.loads(ratify_path.read_text(encoding="utf-8"))
            ratify_data = raw if isinstance(raw, dict) else {}
        except (json.JSONDecodeError, OSError, TypeError):
            ratify_data = {}

    expected = str(ecfg.get("expected_ratify_status", "ratified")).strip() or "ratified"
    if ecfg.get("require_ratify_status_match", True):
        if ratify_data.get("status") != expected:
            raise RuntimeError(
                f"enroll.require_ratify_status_match: run_ratify.json must have status={expected!r}. "
                f"Got {ratify_data.get('status')!r}. Re-run `make ratify`."
            )

    if ecfg.get("require_register_ci_ready", True):
        if ratify_data.get("register_ci_ready") is not True:
            raise RuntimeError(
                "enroll.require_register_ci_ready: run_ratify.json must have register_ci_ready=true. "
                "Re-run `make ratify` after a successful `make vouch`."
            )

    enrolled_at = datetime.now(timezone.utc).isoformat()
    output_root = Path(cfg.get("paths", {}).get("output_root", "outputs")).resolve()

    line_obj: dict[str, Any] = {
        "config_seed": cfg.get("seed"),
        "enrolled_at_utc": enrolled_at,
        "output_root": output_root.as_posix(),
        "pin_aggregate_sha256": ratify_data.get("pin_aggregate_sha256"),
        "ratify_manifest_path": ratify_path.resolve().as_posix(),
        "relay_manifest_path": ratify_data.get("relay_manifest_path"),
        "tier": (cfg.get("experiment") or {}).get("tier"),
        "vouch_manifest_path": ratify_data.get("vouch_manifest_path"),
    }

    root.mkdir(parents=True, exist_ok=True)
    with jsonl_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(line_obj, sort_keys=True) + "\n")

    payload: dict[str, Any] = {
        "enrolled_at_utc": enrolled_at,
        "jsonl_path": jsonl_path.as_posix(),
        "line_appended": True,
        "manifest_path": out_path.as_posix(),
        "ratify_manifest_path": ratify_path.resolve().as_posix(),
    }
    out_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")

    return {
        "dry_run": False,
        "enrolled_at_utc": enrolled_at,
        "jsonl_path": jsonl_path.as_posix(),
        "manifest_path": out_path.as_posix(),
        "ratify_manifest_path": ratify_path.as_posix(),
    }
