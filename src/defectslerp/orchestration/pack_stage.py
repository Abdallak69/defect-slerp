"""Zip the latest snapshot bundle for single-file handoff (after ``snapshot``)."""

from __future__ import annotations

import hashlib
import json
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from defectslerp.orchestration.snapshot_stage import resolve_snapshot_root


def resolve_pack_root(cfg: dict[str, Any]) -> Path:
    """Directory for ``run_pack.json`` and zip outputs (default: ``<output_root>/pack``)."""
    pcfg = cfg.get("pack") or {}
    output_root = Path(cfg.get("paths", {}).get("output_root", "outputs"))
    rel = str(pcfg.get("out_dir", "pack")).strip() or "pack"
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


def _snapshot_manifest_name(cfg: dict[str, Any]) -> str:
    s = str((cfg.get("snapshot") or {}).get("manifest_filename", "snapshot_manifest.json")).strip()
    return s or "snapshot_manifest.json"


def _resolve_snapshot_source_dir(cfg: dict[str, Any]) -> Path:
    """Directory to zip: explicit ``pack.snapshot_subdir`` or newest snapshot subfolder with a manifest."""
    snap_root = resolve_snapshot_root(cfg)
    man_name = _snapshot_manifest_name(cfg)
    pcfg = cfg.get("pack") or {}
    sub = str(pcfg.get("snapshot_subdir", "")).strip()
    if sub:
        dest = (snap_root / sub).resolve()
        root_r = snap_root.resolve()
        try:
            dest.relative_to(root_r)
        except ValueError as exc:
            raise ValueError(f"pack.snapshot_subdir escapes snapshot root: {sub!r}") from exc
        if not dest.is_dir():
            raise FileNotFoundError(f"Snapshot directory not found: {dest}")
        if not (dest / man_name).is_file():
            raise FileNotFoundError(f"Missing {dest / man_name}. Run `make snapshot` for this subdir first.")
        return dest

    candidates: list[Path] = []
    if snap_root.is_dir():
        for d in snap_root.iterdir():
            if d.is_dir() and (d / man_name).is_file():
                candidates.append(d)
    if not candidates:
        raise FileNotFoundError(
            f"No snapshot bundle under {snap_root}. Run `make snapshot` first, "
            "or set `pack.snapshot_subdir` to an existing snapshot folder."
        )
    return max(candidates, key=lambda d: (d / man_name).stat().st_mtime)


def run_pack_stage(cfg: dict[str, Any]) -> dict[str, Any]:
    """Zip the chosen snapshot directory; write ``run_pack.json`` with paths and SHA-256."""
    pcfg = cfg.get("pack") or {}
    pack_root = resolve_pack_root(cfg)
    manifest_name = str(pcfg.get("manifest_filename", "run_pack.json")).strip() or "run_pack.json"
    manifest_path = pack_root / manifest_name
    zip_prefix = str(pcfg.get("zip_prefix", "snapshot")).strip() or "snapshot"

    if pcfg.get("dry_run", False):
        src = _resolve_snapshot_source_dir(cfg)
        safe = "".join(c if c.isalnum() or c in "-._" else "_" for c in src.name)
        zip_planned = pack_root / f"{zip_prefix}_{safe}.zip"
        return {
            "dry_run": True,
            "pack_root": pack_root.as_posix(),
            "source_dir": src.as_posix(),
            "zip_path_planned": zip_planned.as_posix(),
            "manifest_path": manifest_path.as_posix(),
        }

    src = _resolve_snapshot_source_dir(cfg)
    safe = "".join(c if c.isalnum() or c in "-._" else "_" for c in src.name)
    zip_path = pack_root / f"{zip_prefix}_{safe}.zip"

    pack_root.mkdir(parents=True, exist_ok=True)
    if zip_path.exists():
        if pcfg.get("overwrite", True):
            zip_path.unlink()
        else:
            raise FileExistsError(f"Refusing to overwrite existing zip: {zip_path}")

    n_members = 0
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for path in sorted(src.rglob("*"), key=lambda p: p.as_posix()):
            if path.is_file():
                arc = path.relative_to(src).as_posix()
                zf.write(path, arcname=arc)
                n_members += 1

    sha = _sha256_file(zip_path)
    payload: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_dir": src.resolve().as_posix(),
        "zip_path": zip_path.resolve().as_posix(),
        "zip_bytes": int(zip_path.stat().st_size),
        "sha256": sha,
        "n_zip_members": n_members,
        "tier": (cfg.get("experiment") or {}).get("tier"),
        "config_seed": cfg.get("seed"),
    }

    manifest_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")

    return {
        "dry_run": False,
        "manifest_path": manifest_path.as_posix(),
        "zip_path": zip_path.as_posix(),
        "sha256": sha,
        "n_zip_members": n_members,
        "source_dir": src.as_posix(),
    }
