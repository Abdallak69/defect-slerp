"""Copy curated run deliverables into ``<output_root>/export/<subdir>/``."""

from __future__ import annotations

import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from defectslerp.orchestration.archive_stage import resolve_archive_root
from defectslerp.orchestration.complete_stage import resolve_complete_root
from defectslerp.orchestration.provenance_stage import resolve_provenance_root
from defectslerp.orchestration.release_stage import resolve_release_root
from defectslerp.orchestration.verify_stage import resolve_verify_root


def resolve_export_root(cfg: dict[str, Any]) -> Path:
    """Base directory for exports (default: ``<output_root>/export``)."""
    ecfg = cfg.get("export") or {}
    output_root = Path(cfg.get("paths", {}).get("output_root", "outputs"))
    rel = str(ecfg.get("out_dir", "export")).strip() or "export"
    bp = Path(rel)
    return bp if bp.is_absolute() else output_root / bp


def _export_dest(cfg: dict[str, Any]) -> Path:
    ecfg = cfg.get("export") or {}
    root = resolve_export_root(cfg)
    sub = str(ecfg.get("subdir", "latest")).strip() or "latest"
    dest = (root / sub).resolve()
    root_r = root.resolve()
    try:
        dest.relative_to(root_r)
    except ValueError as exc:
        raise ValueError(f"export subdir escapes export root: {sub!r}") from exc
    return dest


def resolve_export_dest_dir(cfg: dict[str, Any]) -> Path:
    """Resolved handoff directory for the current export (``<export_root>/<subdir>``)."""
    return _export_dest(cfg)


def _zip_path(cfg: dict[str, Any]) -> Path | None:
    rm = resolve_release_root(cfg) / "release_manifest.json"
    if not rm.is_file():
        return None
    try:
        data = json.loads(rm.read_text(encoding="utf-8"))
        p = data.get("zip_path")
        return Path(str(p)) if p else None
    except (json.JSONDecodeError, OSError, TypeError):
        return None


def _gather_pairs(cfg: dict[str, Any]) -> list[tuple[Path, str]]:
    """``(source, dest_basename)`` for existing files only."""
    paper_root = Path(cfg.get("paths", {}).get("paper_root", "paper"))
    output_root = Path(cfg.get("paths", {}).get("output_root", "outputs"))
    ecfg = cfg.get("export") or {}
    pairs: list[tuple[Path, str]] = []

    def add(path: Path, name: str) -> None:
        if path.is_file():
            pairs.append((path, name))

    add(resolve_complete_root(cfg) / "run_complete.json", "run_complete.json")
    add(resolve_provenance_root(cfg) / "run_provenance.json", "run_provenance.json")
    add(resolve_verify_root(cfg) / "verify_report.json", "verify_report.json")
    add(resolve_release_root(cfg) / "release_manifest.json", "release_manifest.json")
    add(resolve_release_root(cfg) / "archive.sha256", "archive.sha256")
    add(resolve_archive_root(cfg) / "archive_manifest.json", "archive_manifest.json")

    zp = _zip_path(cfg)
    if zp is not None and zp.is_file():
        pairs.append((zp, zp.name))

    if ecfg.get("include_eval_chain", True):
        add(output_root / "eval" / "summary.json", "eval_summary.json")
        add(output_root / "quality" / "summary.json", "quality_summary.json")
        add(output_root / "stats.json", "stats.json")
        add(output_root / "results.csv", "results.csv")

    if ecfg.get("include_report", True):
        add(output_root / "report" / "index.md", "report_index.md")
        add(output_root / "report" / "summary.json", "report_summary.json")

    fig = str(cfg.get("figures", {}).get("macro_f1_chart_filename", "macro_f1_by_condition.png"))
    if ecfg.get("include_figure", True):
        add(paper_root / "figs" / fig, fig)

    for raw in ecfg.get("extra_paths") or []:
        if isinstance(raw, dict):
            p = raw.get("path")
            name = raw.get("name")
            if p and name:
                add(Path(str(p)), str(name))
        elif isinstance(raw, str) and raw.strip():
            p = Path(raw)
            add(p, p.name)

    return pairs


def run_export_stage(cfg: dict[str, Any]) -> dict[str, Any]:
    """Copy gathered files into the export directory and write ``export_manifest.json``."""
    ecfg = cfg.get("export") or {}
    dest = _export_dest(cfg)
    manifest_name = str(ecfg.get("manifest_filename", "export_manifest.json")).strip() or "export_manifest.json"

    pairs = _gather_pairs(cfg)
    if ecfg.get("dry_run", False):
        return {
            "dry_run": True,
            "dest_dir": dest.as_posix(),
            "planned_n_files": len(pairs),
        }

    if not pairs and not ecfg.get("allow_empty", False):
        raise FileNotFoundError(
            "Nothing to export. Run through `provenance` (and earlier stages) first, "
            "or set `export.allow_empty: true`."
        )

    if ecfg.get("clean_dest", True) and dest.exists():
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
