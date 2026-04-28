"""Finalize a run: checksum the archive zip and record provenance under ``outputs/release/``."""

from __future__ import annotations

import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from defectslerp.orchestration.archive_stage import resolve_archive_root


def resolve_release_root(cfg: dict[str, Any]) -> Path:
    """Directory for ``release_manifest.json`` (default: ``<output_root>/release``)."""
    rcfg = cfg.get("release") or {}
    output_root = Path(cfg.get("paths", {}).get("output_root", "outputs"))
    rel = str(rcfg.get("out_dir", "release")).strip() or "release"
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


def _git_revision(cfg: dict[str, Any]) -> str | None:
    rcfg = cfg.get("release") or {}
    if not rcfg.get("record_git_revision", True):
        return None
    cwd = rcfg.get("git_cwd")
    git_cwd = Path(str(cwd)) if cwd else Path.cwd()
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=git_cwd if git_cwd.is_dir() else None,
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    line = (proc.stdout or "").strip()
    return line or None


def run_release_stage(cfg: dict[str, Any]) -> dict[str, Any]:
    """Load ``archive_manifest.json``, hash the zip, optionally capture git HEAD, write manifest."""
    rcfg = cfg.get("release") or {}
    release_root = resolve_release_root(cfg)
    manifest_path = release_root / "release_manifest.json"
    checksum_path = release_root / "archive.sha256"

    if rcfg.get("dry_run", False):
        return {
            "dry_run": True,
            "release_root": release_root.as_posix(),
            "manifest_path": manifest_path.as_posix(),
        }

    arc_manifest = resolve_archive_root(cfg) / "archive_manifest.json"
    if not arc_manifest.is_file():
        raise FileNotFoundError(
            f"Missing {arc_manifest}. Run `make archive` after bundle/verify so a zip exists."
        )

    arc_data = json.loads(arc_manifest.read_text(encoding="utf-8"))
    zip_raw = arc_data.get("zip_path")
    if not zip_raw:
        raise ValueError(f"No zip_path in {arc_manifest}")
    zip_path = Path(zip_raw)
    if not zip_path.is_file():
        raise FileNotFoundError(f"Archived zip not found at {zip_path}")

    sha = _sha256_file(zip_path)
    git_rev = _git_revision(cfg)
    exp = cfg.get("experiment", {})
    version = rcfg.get("version") or cfg.get("seed")

    payload: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "archive_manifest_path": arc_manifest.as_posix(),
        "zip_path": zip_path.resolve().as_posix(),
        "zip_bytes": zip_path.stat().st_size,
        "sha256": sha,
        "tier": exp.get("tier"),
        "release_version_note": version,
        "git_revision": git_rev,
        "n_files_packed": arc_data.get("n_files"),
        "prefer_mirror_used": arc_data.get("prefer_mirror_used"),
    }

    release_root.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    # GNU coreutils style: "<hash>  <filename>" for `sha256sum -c`
    checksum_path.write_text(f"{sha}  {zip_path.name}\n", encoding="utf-8")

    return {
        "dry_run": False,
        "release_root": release_root.as_posix(),
        "manifest_path": manifest_path.as_posix(),
        "checksum_path": checksum_path.as_posix(),
        "sha256": sha,
        "zip_path": zip_path.as_posix(),
        "git_revision": git_rev,
    }
