"""Append-only catalog after ``belay`` (enroll-tail belay recorded for audit)."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from defectslerp.orchestration.belay_stage import resolve_belay_root


def resolve_warp_root(cfg: dict[str, Any]) -> Path:
    """Directory for ``run_warp.json`` and belayed-tail JSONL (default: ``<output_root>/warp``)."""
    wcfg = cfg.get("warp") or {}
    output_root = Path(cfg.get("paths", {}).get("output_root", "outputs"))
    rel = str(wcfg.get("out_dir", "warp")).strip() or "warp"
    bp = Path(rel)
    return bp if bp.is_absolute() else output_root / bp


def _belay_manifest_path(cfg: dict[str, Any]) -> Path:
    bcfg = cfg.get("belay") or {}
    name = str(bcfg.get("manifest_filename", "run_belay.json")).strip() or "run_belay.json"
    return resolve_belay_root(cfg) / name


def warp_run_manifest_path(cfg: dict[str, Any]) -> Path:
    wcfg = cfg.get("warp") or {}
    man_name = str(wcfg.get("manifest_filename", "run_warp.json")).strip() or "run_warp.json"
    return resolve_warp_root(cfg) / man_name


def warp_jsonl_path(cfg: dict[str, Any]) -> Path:
    wcfg = cfg.get("warp") or {}
    jsonl_name = (
        str(wcfg.get("jsonl_filename", "belayed_tail_runs.jsonl")).strip() or "belayed_tail_runs.jsonl"
    )
    return resolve_warp_root(cfg) / jsonl_name


def _sha256_file(path: Path, chunk: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            block = fh.read(chunk)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def compute_warp_catalog_fingerprint(cfg: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    """SHA-256 per warp artifact and aggregate (same canonicalization as ``run_haul_stage``)."""
    targets: dict[str, Path] = {
        "warp_jsonl": warp_jsonl_path(cfg),
        "warp_manifest": warp_run_manifest_path(cfg),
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


def run_warp_stage(cfg: dict[str, Any]) -> dict[str, Any]:
    """Append one JSON line for a belayed enroll-tail run and write ``run_warp.json``."""
    wcfg = cfg.get("warp") or {}
    root = resolve_warp_root(cfg)
    out_path = warp_run_manifest_path(cfg)
    jsonl_path = warp_jsonl_path(cfg)
    belay_path = _belay_manifest_path(cfg)

    if wcfg.get("dry_run", False):
        return {
            "belay_manifest_path": belay_path.as_posix(),
            "dry_run": True,
            "jsonl_path": jsonl_path.as_posix(),
            "manifest_path": out_path.as_posix(),
        }

    if wcfg.get("require_belay_manifest", True) and not belay_path.is_file():
        raise FileNotFoundError(
            f"Missing {belay_path}. Run `make belay` first, or set `warp.require_belay_manifest: false`."
        )

    belay_data: dict[str, Any] = {}
    if belay_path.is_file():
        try:
            raw = json.loads(belay_path.read_text(encoding="utf-8"))
            belay_data = raw if isinstance(raw, dict) else {}
        except (json.JSONDecodeError, OSError, TypeError):
            belay_data = {}

    expected = str(wcfg.get("expected_belay_status", "belayed")).strip() or "belayed"
    if wcfg.get("require_belay_status_match", True):
        if belay_data.get("status") != expected:
            raise RuntimeError(
                f"warp.require_belay_status_match: run_belay.json must have status={expected!r}. "
                f"Got {belay_data.get('status')!r}. Re-run `make belay`."
            )

    if wcfg.get("require_enroll_tail_ci_ready", True):
        if belay_data.get("enroll_tail_ci_ready") is not True:
            raise RuntimeError(
                "warp.require_enroll_tail_ci_ready: run_belay.json must have enroll_tail_ci_ready=true. "
                "Re-run `make belay` after a successful `make cleat`."
            )

    warped_at = datetime.now(timezone.utc).isoformat()
    output_root = Path(cfg.get("paths", {}).get("output_root", "outputs")).resolve()

    line_obj: dict[str, Any] = {
        "belay_manifest_path": belay_path.resolve().as_posix(),
        "buoy_manifest_path": belay_data.get("buoy_manifest_path"),
        "cleat_manifest_path": belay_data.get("cleat_manifest_path"),
        "config_seed": cfg.get("seed"),
        "moor_aggregate_sha256": belay_data.get("moor_aggregate_sha256"),
        "output_root": output_root.as_posix(),
        "tier": (cfg.get("experiment") or {}).get("tier"),
        "warped_at_utc": warped_at,
    }

    root.mkdir(parents=True, exist_ok=True)
    with jsonl_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(line_obj, sort_keys=True) + "\n")

    payload: dict[str, Any] = {
        "belay_manifest_path": belay_path.resolve().as_posix(),
        "jsonl_path": jsonl_path.as_posix(),
        "line_appended": True,
        "manifest_path": out_path.as_posix(),
        "warped_at_utc": warped_at,
    }
    out_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")

    return {
        "dry_run": False,
        "jsonl_path": jsonl_path.as_posix(),
        "manifest_path": out_path.as_posix(),
        "belay_manifest_path": belay_path.as_posix(),
        "warped_at_utc": warped_at,
    }
