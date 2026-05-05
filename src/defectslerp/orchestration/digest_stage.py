"""SHA-256 fingerprints of tail manifests after ``index`` (witness / finish / index)."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from defectslerp.orchestration.finish_stage import resolve_finish_root
from defectslerp.orchestration.index_stage import resolve_index_root
from defectslerp.orchestration.witness_stage import resolve_witness_root


def resolve_digest_root(cfg: dict[str, Any]) -> Path:
    """Directory for ``run_digest.json`` (default: ``<output_root>/digest``)."""
    dcfg = cfg.get("digest") or {}
    output_root = Path(cfg.get("paths", {}).get("output_root", "outputs"))
    rel = str(dcfg.get("out_dir", "digest")).strip() or "digest"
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


def _witness_manifest_path(cfg: dict[str, Any]) -> Path:
    wcfg = cfg.get("witness") or {}
    name = str(wcfg.get("manifest_filename", "run_witness.json")).strip() or "run_witness.json"
    return resolve_witness_root(cfg) / name


def _finish_manifest_path(cfg: dict[str, Any]) -> Path:
    fcfg = cfg.get("finish") or {}
    name = str(fcfg.get("manifest_filename", "run_finish.json")).strip() or "run_finish.json"
    return resolve_finish_root(cfg) / name


def _index_paths(cfg: dict[str, Any]) -> tuple[Path, Path]:
    icfg = cfg.get("index") or {}
    root = resolve_index_root(cfg)
    man = str(icfg.get("manifest_filename", "run_index.json")).strip() or "run_index.json"
    jl = str(icfg.get("jsonl_filename", "runs_index.jsonl")).strip() or "runs_index.jsonl"
    return root / man, root / jl


def compute_tail_fingerprint(cfg: dict[str, Any]) -> tuple[str, dict[str, Any], list[str]]:
    """SHA-256 per tail file plus canonical aggregate (same rules as ``run_digest_stage``)."""
    witness_p = _witness_manifest_path(cfg)
    finish_p = _finish_manifest_path(cfg)
    index_man_p, index_jsonl_p = _index_paths(cfg)
    targets: dict[str, Path] = {
        "witness_manifest": witness_p,
        "finish_manifest": finish_p,
        "index_manifest": index_man_p,
        "index_jsonl": index_jsonl_p,
    }
    files_out: dict[str, Any] = {}
    missing: list[str] = []
    for key, path in targets.items():
        if path.is_file():
            files_out[key] = {
                "path": path.resolve().as_posix(),
                "sha256": _sha256_file(path),
                "present": True,
            }
        else:
            missing.append(key)
            files_out[key] = {
                "path": path.as_posix(),
                "sha256": None,
                "present": False,
            }
    canon_parts = [f"{k}={files_out[k]['sha256']}\n" for k in sorted(files_out) if files_out[k]["sha256"]]
    aggregate = hashlib.sha256("".join(canon_parts).encode("utf-8")).hexdigest()
    return aggregate, files_out, missing


def run_digest_stage(cfg: dict[str, Any]) -> dict[str, Any]:
    """Write ``run_digest.json`` with per-file SHA-256 and a deterministic aggregate hash."""
    dcfg = cfg.get("digest") or {}
    root = resolve_digest_root(cfg)
    out_name = str(dcfg.get("manifest_filename", "run_digest.json")).strip() or "run_digest.json"
    out_path = root / out_name

    index_man_p = _index_paths(cfg)[0]
    targets: dict[str, Path] = {
        "witness_manifest": _witness_manifest_path(cfg),
        "finish_manifest": _finish_manifest_path(cfg),
        "index_manifest": index_man_p,
        "index_jsonl": _index_paths(cfg)[1],
    }

    if dcfg.get("dry_run", False):
        return {
            "dry_run": True,
            "manifest_path": out_path.as_posix(),
            "targets": {k: p.as_posix() for k, p in targets.items()},
        }

    if dcfg.get("require_index_manifest", True) and not index_man_p.is_file():
        raise FileNotFoundError(
            f"Missing {index_man_p}. Run `make index` first, or set "
            "`digest.require_index_manifest: false`."
        )

    allow_missing = bool(dcfg.get("allow_missing", False))
    aggregate, files_out, missing = compute_tail_fingerprint(cfg)

    if missing and not allow_missing:
        raise FileNotFoundError(
            "digest.allow_missing is false but the following files are missing: "
            + ", ".join(missing)
            + ". Run the pipeline through `make index`, or set `digest.allow_missing: true`."
        )

    payload: dict[str, Any] = {
        "aggregate_sha256": aggregate,
        "computed_at_utc": datetime.now(timezone.utc).isoformat(),
        "files": files_out,
    }
    if missing:
        payload["missing_keys"] = missing

    root.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")

    return {
        "dry_run": False,
        "aggregate_sha256": aggregate,
        "manifest_path": out_path.as_posix(),
    }
