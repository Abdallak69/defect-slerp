"""Zip Tier-0 artifacts for handoff (after bundle / verify)."""

from __future__ import annotations

import json
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from defectslerp.orchestration.bundle_stage import bundle_artifact_specs, resolve_bundle_root
from defectslerp.orchestration.verify_stage import resolve_verify_root


def resolve_archive_root(cfg: dict[str, Any]) -> Path:
    """Directory for ``*.zip`` and ``archive_manifest.json`` (default: ``<output_root>/archive``)."""
    acfg = cfg.get("archive") or {}
    output_root = Path(cfg.get("paths", {}).get("output_root", "outputs"))
    rel = str(acfg.get("out_dir", "archive")).strip() or "archive"
    bp = Path(rel)
    return bp if bp.is_absolute() else output_root / bp


def _arc_name(path: Path, output_root: Path, paper_root: Path) -> str:
    path = path.resolve()
    out_r = output_root.resolve()
    pap_r = paper_root.resolve()
    try:
        return "outputs/" + path.relative_to(out_r).as_posix()
    except ValueError:
        pass
    try:
        return "paper/" + path.relative_to(pap_r).as_posix()
    except ValueError:
        return path.name


def _mirror_files(bundle_root: Path) -> list[tuple[str, Path]]:
    mirror = bundle_root / "mirror"
    if not mirror.is_dir():
        return []
    out: list[tuple[str, Path]] = []
    for f in sorted(mirror.rglob("*")):
        if f.is_file():
            arc = "mirror/" + f.relative_to(mirror).as_posix()
            out.append((arc, f))
    return out


def _artifact_fallback_paths(cfg: dict[str, Any]) -> list[tuple[str, Path]]:
    output_root = Path(cfg.get("paths", {}).get("output_root", "outputs"))
    paper_root = Path(cfg.get("paths", {}).get("paper_root", "paper"))
    acfg = cfg.get("archive") or {}
    out: list[tuple[str, Path]] = []
    seen_arc: set[str] = set()

    def add(arc: str, p: Path) -> None:
        if not p.is_file() or arc in seen_arc:
            return
        seen_arc.add(arc)
        out.append((arc, p))

    for _name, p in bundle_artifact_specs(cfg):
        add(_arc_name(p, output_root, paper_root), p)

    bundle_man = resolve_bundle_root(cfg) / "bundle_manifest.json"
    add(_arc_name(bundle_man, output_root, paper_root), bundle_man)
    verify_rep = resolve_verify_root(cfg) / "verify_report.json"
    add(_arc_name(verify_rep, output_root, paper_root), verify_rep)

    if acfg.get("include_report", True):
        for rel in ("report/index.md", "report/summary.json"):
            p = output_root / rel
            add(_arc_name(p, output_root, paper_root), p)

    for i, raw in enumerate(acfg.get("extra_paths") or []):
        if isinstance(raw, str) and raw.strip():
            p = Path(raw)
            add(f"extra/{i}_{p.name}" if p.name else f"extra/{i}", p)
        elif isinstance(raw, dict):
            label = str(raw.get("arcname") or raw.get("name") or f"extra/{i}")
            pth = raw.get("path")
            if pth:
                add(label, Path(str(pth)))

    return out


def _collect_zip_entries(cfg: dict[str, Any]) -> tuple[list[tuple[str, Path]], bool]:
    acfg = cfg.get("archive") or {}
    bundle_root = resolve_bundle_root(cfg)
    if acfg.get("prefer_mirror", True):
        mirror_entries = _mirror_files(bundle_root)
        if mirror_entries:
            return mirror_entries, True
    return _artifact_fallback_paths(cfg), False


def run_archive_stage(cfg: dict[str, Any]) -> dict[str, Any]:
    """Create a timestamped zip under the archive directory and write ``archive_manifest.json``."""
    acfg = cfg.get("archive") or {}
    archive_root = resolve_archive_root(cfg)
    manifest_path = archive_root / "archive_manifest.json"
    prefix = str(acfg.get("zip_prefix", "defect-slerp")).strip() or "defect-slerp"

    if acfg.get("dry_run", False):
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        zip_path = archive_root / f"{prefix}-{stamp}.zip"
        return {
            "dry_run": True,
            "archive_root": archive_root.as_posix(),
            "zip_path_planned": zip_path.as_posix(),
            "manifest_path": manifest_path.as_posix(),
        }

    if acfg.get("fail_if_verify_failed", False):
        vr = resolve_verify_root(cfg) / "verify_report.json"
        if vr.is_file():
            payload = json.loads(vr.read_text(encoding="utf-8"))
            if not payload.get("pass"):
                raise RuntimeError(
                    "`verify_report.json` indicates failure. Fix upstream stages or set "
                    "`archive.fail_if_verify_failed: false`."
                )

    entries, used_mirror = _collect_zip_entries(cfg)
    if not entries:
        raise FileNotFoundError(
            "Nothing to archive. Run `make bundle` (optionally with `bundle.copy: true` for "
            "a mirror), complete evaluate/stats/report, or add `archive.extra_paths`."
        )

    archive_root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    zip_path = archive_root / f"{prefix}-{stamp}.zip"

    written: list[dict[str, Any]] = []
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for arcname, path in entries:
            zf.write(path, arcname)
            written.append({"arcname": arcname, "path": path.as_posix(), "bytes": path.stat().st_size})

    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "zip_path": zip_path.as_posix(),
        "n_files": len(written),
        "prefer_mirror_used": used_mirror,
        "entries": written,
    }
    manifest_path.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")

    return {
        "dry_run": False,
        "archive_root": archive_root.as_posix(),
        "zip_path": zip_path.as_posix(),
        "manifest_path": manifest_path.as_posix(),
        "n_files": len(written),
    }
