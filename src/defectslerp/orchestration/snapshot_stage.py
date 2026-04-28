"""Copy terminal manifests into a dated folder under ``<output_root>/snapshot/``."""

from __future__ import annotations

import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from defectslerp.orchestration.closeout_stage import resolve_closeout_root
from defectslerp.orchestration.export_stage import resolve_export_dest_dir
from defectslerp.orchestration.gate_stage import resolve_gate_root
from defectslerp.orchestration.publish_stage import resolve_publish_root
from defectslerp.orchestration.receipt_stage import resolve_receipt_file
from defectslerp.orchestration.seal_stage import resolve_seal_root


def resolve_snapshot_root(cfg: dict[str, Any]) -> Path:
    """Base directory for snapshots (default: ``<output_root>/snapshot``)."""
    scfg = cfg.get("snapshot") or {}
    output_root = Path(cfg.get("paths", {}).get("output_root", "outputs"))
    rel = str(scfg.get("out_dir", "snapshot")).strip() or "snapshot"
    bp = Path(rel)
    return bp if bp.is_absolute() else output_root / bp


def _snapshot_dest(cfg: dict[str, Any]) -> Path:
    scfg = cfg.get("snapshot") or {}
    root = resolve_snapshot_root(cfg)
    sub = str(scfg.get("subdir", "")).strip()
    if not sub:
        sub = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    dest = (root / sub).resolve()
    root_r = root.resolve()
    try:
        dest.relative_to(root_r)
    except ValueError as exc:
        raise ValueError(f"snapshot subdir escapes snapshot root: {sub!r}") from exc
    return dest


def _gather_pairs(cfg: dict[str, Any]) -> list[tuple[Path, str]]:
    scfg = cfg.get("snapshot") or {}
    pairs: list[tuple[Path, str]] = []

    def add(src: Path, dest_name: str) -> None:
        if src.is_file():
            pairs.append((src, dest_name))

    coco = cfg.get("closeout") or {}
    co_name = str(coco.get("manifest_filename", "run_closeout.json")).strip() or "run_closeout.json"
    if scfg.get("include_closeout", True):
        add(resolve_closeout_root(cfg) / co_name, co_name)

    pub = cfg.get("publish") or {}
    pub_name = str(pub.get("manifest_filename", "run_publish.json")).strip() or "run_publish.json"
    if scfg.get("include_publish", True):
        add(resolve_publish_root(cfg) / pub_name, pub_name)

    scfg_seal = cfg.get("seal") or {}
    seal_name = str(scfg_seal.get("manifest_filename", "run_seal.json")).strip() or "run_seal.json"
    if scfg.get("include_seal", True):
        add(resolve_seal_root(cfg) / seal_name, seal_name)

    gcfg = cfg.get("gate") or {}
    gate_name = str(gcfg.get("manifest_filename", "run_gate.json")).strip() or "run_gate.json"
    if scfg.get("include_gate", True):
        add(resolve_gate_root(cfg) / gate_name, gate_name)

    ecfg = cfg.get("export") or {}
    ex_man = str(ecfg.get("manifest_filename", "export_manifest.json")).strip() or "export_manifest.json"
    if scfg.get("include_export_manifest", True):
        add(resolve_export_dest_dir(cfg) / ex_man, "export_manifest.json")

    if scfg.get("include_receipt_log", True):
        add(resolve_receipt_file(cfg), "receipt_runs.jsonl")

    return pairs


def run_snapshot_stage(cfg: dict[str, Any]) -> dict[str, Any]:
    """Copy gathered files into ``snapshot/<subdir>/`` and write ``snapshot_manifest.json``."""
    scfg = cfg.get("snapshot") or {}
    dest = _snapshot_dest(cfg)
    manifest_name = str(scfg.get("manifest_filename", "snapshot_manifest.json")).strip() or "snapshot_manifest.json"

    pairs = _gather_pairs(cfg)

    if scfg.get("dry_run", False):
        return {
            "dry_run": True,
            "dest_dir": dest.as_posix(),
            "planned_n_files": len(pairs),
        }

    if not pairs and not scfg.get("allow_empty", False):
        raise FileNotFoundError(
            "Nothing to snapshot. Run through `closeout` (and earlier stages) first, "
            "or set `snapshot.allow_empty: true`."
        )

    if scfg.get("clean_dest", True) and dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True, exist_ok=True)

    copied: list[dict[str, Any]] = []
    for src, name in pairs:
        dst = dest / name
        shutil.copy2(src, dst)
        copied.append({"src": src.as_posix(), "dest": dst.as_posix(), "bytes": int(dst.stat().st_size)})

    summary: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dest_dir": dest.as_posix(),
        "n_files": len(copied),
        "files": copied,
    }
    (dest / manifest_name).write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")

    return {
        "dry_run": False,
        "dest_dir": dest.as_posix(),
        "manifest_path": (dest / manifest_name).as_posix(),
        "n_copied": len(copied),
    }
