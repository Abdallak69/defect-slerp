"""Copy the pack zip + manifest into a stable handoff folder (after ``pack``)."""

from __future__ import annotations

import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from defectslerp.orchestration.pack_stage import resolve_pack_root


def resolve_handoff_root(cfg: dict[str, Any]) -> Path:
    """Base directory for handoff bundles (default: ``<output_root>/handoff``)."""
    hcfg = cfg.get("handoff") or {}
    output_root = Path(cfg.get("paths", {}).get("output_root", "outputs"))
    rel = str(hcfg.get("out_dir", "handoff")).strip() or "handoff"
    bp = Path(rel)
    return bp if bp.is_absolute() else output_root / bp


def _pack_manifest_path(cfg: dict[str, Any]) -> Path:
    pcfg = cfg.get("pack") or {}
    name = str(pcfg.get("manifest_filename", "run_pack.json")).strip() or "run_pack.json"
    return resolve_pack_root(cfg) / name


def _handoff_dest(cfg: dict[str, Any]) -> Path:
    hcfg = cfg.get("handoff") or {}
    root = resolve_handoff_root(cfg)
    sub = str(hcfg.get("subdir", "latest")).strip() or "latest"
    dest = (root / sub).resolve()
    root_r = root.resolve()
    try:
        dest.relative_to(root_r)
    except ValueError as exc:
        raise ValueError(f"handoff subdir escapes handoff root: {sub!r}") from exc
    return dest


def run_handoff_stage(cfg: dict[str, Any]) -> dict[str, Any]:
    """Copy ``run_pack.json`` and its zip into ``handoff/<subdir>/``; write ``handoff_manifest.json``."""
    hcfg = cfg.get("handoff") or {}
    dest = _handoff_dest(cfg)
    manifest_name = str(hcfg.get("manifest_filename", "handoff_manifest.json")).strip() or "handoff_manifest.json"
    zip_dest_name = str(hcfg.get("zip_dest_name", "bundle.zip")).strip() or "bundle.zip"
    pack_manifest_dest = str(hcfg.get("pack_manifest_dest", "run_pack.json")).strip() or "run_pack.json"

    pack_manifest_src = _pack_manifest_path(cfg)

    if hcfg.get("dry_run", False):
        zip_planned = "—"
        if pack_manifest_src.is_file():
            try:
                data = json.loads(pack_manifest_src.read_text(encoding="utf-8"))
                zp = data.get("zip_path")
                zip_planned = str(zp) if zp else "—"
            except (json.JSONDecodeError, OSError, TypeError):
                pass
        return {
            "dry_run": True,
            "dest_dir": dest.as_posix(),
            "pack_manifest_path": pack_manifest_src.as_posix(),
            "zip_path_planned": zip_planned,
        }

    if not pack_manifest_src.is_file():
        raise FileNotFoundError(
            f"Missing {pack_manifest_src}. Run `make pack` first, or set paths after generating the pack manifest."
        )

    try:
        pack_data = json.loads(pack_manifest_src.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as exc:
        raise FileNotFoundError(f"Unreadable pack manifest {pack_manifest_src}: {exc}") from exc

    zip_raw = pack_data.get("zip_path")
    if not zip_raw:
        raise FileNotFoundError(f"No zip_path in {pack_manifest_src}")
    zip_src = Path(str(zip_raw))
    if not zip_src.is_file():
        raise FileNotFoundError(f"Pack zip not found at {zip_src}")

    if hcfg.get("verify_zip_sha256", True):
        expected = pack_data.get("sha256")
        if isinstance(expected, str) and len(expected) == 64:
            digest = hashlib.sha256()
            with zip_src.open("rb") as fh:
                for chunk in iter(lambda: fh.read(1024 * 1024), b""):
                    digest.update(chunk)
            actual = digest.hexdigest()
            if actual != expected:
                raise ValueError(
                    f"Pack zip SHA-256 mismatch (manifest {expected[:12]}… vs disk {actual[:12]}…). "
                    "Re-run `make pack` or set `handoff.verify_zip_sha256: false`."
                )

    if hcfg.get("clean_dest", True) and dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True, exist_ok=True)

    dst_zip = dest / zip_dest_name
    dst_pack = dest / pack_manifest_dest
    shutil.copy2(zip_src, dst_zip)
    shutil.copy2(pack_manifest_src, dst_pack)

    copied: list[dict[str, Any]] = [
        {"src": zip_src.as_posix(), "dest": dst_zip.as_posix(), "bytes": int(dst_zip.stat().st_size)},
        {
            "src": pack_manifest_src.as_posix(),
            "dest": dst_pack.as_posix(),
            "bytes": int(dst_pack.stat().st_size),
        },
    ]

    summary: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dest_dir": dest.as_posix(),
        "n_files": len(copied),
        "files": copied,
        "sha256": pack_data.get("sha256"),
    }
    (dest / manifest_name).write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")

    return {
        "dry_run": False,
        "dest_dir": dest.as_posix(),
        "manifest_path": (dest / manifest_name).as_posix(),
        "n_copied": len(copied),
        "zip_dest": dst_zip.as_posix(),
    }
