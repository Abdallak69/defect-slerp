"""Fingerprint the export handoff directory (SHA-256 per file + bundle digest)."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from defectslerp.orchestration.export_stage import resolve_export_dest_dir


def resolve_seal_root(cfg: dict[str, Any]) -> Path:
    """Directory for ``run_seal.json`` (default: ``<output_root>/seal``)."""
    scfg = cfg.get("seal") or {}
    output_root = Path(cfg.get("paths", {}).get("output_root", "outputs"))
    rel = str(scfg.get("out_dir", "seal")).strip() or "seal"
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


def _export_manifest_path(cfg: dict[str, Any], export_dest: Path) -> Path:
    ecfg = cfg.get("export") or {}
    name = str(ecfg.get("manifest_filename", "export_manifest.json")).strip() or "export_manifest.json"
    return export_dest / name


def run_seal_stage(cfg: dict[str, Any]) -> dict[str, Any]:
    """Hash every file under the export handoff directory; write ``run_seal.json``."""
    scfg = cfg.get("seal") or {}
    seal_root = resolve_seal_root(cfg)
    out_name = str(scfg.get("manifest_filename", "run_seal.json")).strip() or "run_seal.json"
    out_path = seal_root / out_name

    export_dest = resolve_export_dest_dir(cfg)
    export_manifest_path = _export_manifest_path(cfg, export_dest)

    if scfg.get("dry_run", False):
        return {
            "dry_run": True,
            "export_dest": export_dest.as_posix(),
            "seal_path": out_path.as_posix(),
        }

    if not export_dest.is_dir():
        raise FileNotFoundError(
            f"Export handoff directory missing: {export_dest}. Run `export` first."
        )

    if scfg.get("require_export_manifest", True) and not export_manifest_path.is_file():
        raise FileNotFoundError(
            f"Missing export manifest {export_manifest_path}. Run `export` first "
            "or set `seal.require_export_manifest: false`."
        )

    files = sorted(
        (p for p in export_dest.rglob("*") if p.is_file()),
        key=lambda p: p.relative_to(export_dest).as_posix(),
    )

    if not files and not scfg.get("allow_empty", False):
        raise FileNotFoundError(
            f"No files under {export_dest} to seal. Run `export` or set `seal.allow_empty: true`."
        )

    entries: list[dict[str, Any]] = []
    for path in files:
        rel = path.relative_to(export_dest).as_posix()
        entries.append(
            {
                "relative_path": rel,
                "sha256": _sha256_file(path),
                "bytes": int(path.stat().st_size),
            }
        )

    entries.sort(key=lambda e: e["relative_path"])
    canon = "".join(f"{e['relative_path']}\t{e['sha256']}\n" for e in entries)
    bundle_sha256 = hashlib.sha256(canon.encode("utf-8")).hexdigest()

    payload: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "export_dest": export_dest.as_posix(),
        "export_manifest_path": export_manifest_path.as_posix()
        if export_manifest_path.is_file()
        else None,
        "n_files": len(entries),
        "files": entries,
        "bundle_sha256": bundle_sha256,
    }

    seal_root.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")

    return {
        "dry_run": False,
        "seal_path": out_path.as_posix(),
        "export_dest": export_dest.as_posix(),
        "bundle_sha256": bundle_sha256,
        "n_files": len(entries),
    }
