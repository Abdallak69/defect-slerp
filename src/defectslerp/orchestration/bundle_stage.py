"""Collect release artifacts under ``outputs/bundle/`` (manifest + optional mirror copy)."""

from __future__ import annotations

import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from defectslerp.orchestration.quality_stage import resolve_quality_output_dir


def resolve_bundle_root(cfg: dict[str, Any]) -> Path:
    """Directory containing ``bundle_manifest.json`` (default: ``<output_root>/bundle``)."""
    bcfg = cfg.get("bundle") or {}
    output_root = Path(cfg.get("paths", {}).get("output_root", "outputs"))
    rel_out = str(bcfg.get("out_dir", "bundle")).strip() or "bundle"
    bp = Path(rel_out)
    return bp if bp.is_absolute() else output_root / bp


def _mirror_path(bundle_root: Path, output_root: Path, paper_root: Path, src: Path) -> Path:
    """Place mirrored files under ``bundle_root/mirror/{outputs|paper}/…``."""
    mirror = bundle_root / "mirror"
    out_r = output_root.resolve()
    pap_r = paper_root.resolve()
    src_r = src.resolve()
    try:
        rel = src_r.relative_to(out_r)
        return mirror / "outputs" / rel
    except ValueError:
        pass
    try:
        rel = src_r.relative_to(pap_r)
        return mirror / "paper" / rel
    except ValueError:
        return mirror / "other" / src_r.name


def _quality_metrics_artifact_path(cfg: dict[str, Any], output_root: Path) -> Path:
    """Return active quality metrics, or latest summary metrics when active output is absent."""
    metrics_path = resolve_quality_output_dir(cfg) / "quality_metrics.json"
    if metrics_path.is_file():
        return metrics_path

    summary_path = output_root / "quality" / "summary.json"
    if not summary_path.is_file():
        return metrics_path
    try:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return metrics_path

    latest = summary.get("latest_metrics_path") if isinstance(summary, dict) else None
    if isinstance(latest, str) and latest.strip():
        return Path(latest)
    return metrics_path


def _is_cpu_submission(cfg: dict[str, Any]) -> bool:
    exp = cfg.get("experiment") or {}
    conditions = {str(c).upper() for c in exp.get("conditions", [])}
    raw = str(exp.get("submission_mode", "")).strip().lower()
    return raw in {"cpu_fallback", "pipeline_c_cpu"} or conditions == {"E0", "E2"}


def _cpu_seeds(cfg: dict[str, Any]) -> list[int]:
    exp = cfg.get("experiment") or {}
    data = cfg.get("data") or {}
    raw = exp.get("mvp_seeds") or data.get("seeds") or [cfg.get("seed", 42)]
    return [int(seed) for seed in raw]


def bundle_artifact_specs(cfg: dict[str, Any]) -> list[tuple[str, Path]]:
    paths = cfg.get("paths", {})
    output_root = Path(paths.get("output_root", "outputs"))
    paper_root = Path(paths.get("paper_root", "paper"))
    fig_name = str(cfg.get("figures", {}).get("macro_f1_chart_filename", "macro_f1_by_condition.png"))
    extra = cfg.get("bundle", {}).get("extra_paths") or []
    specs: list[tuple[str, Path]] = [
        ("run_manifest", output_root / "manifest.json"),
        ("quality_summary", output_root / "quality" / "summary.json"),
        ("stats_json", output_root / "stats.json"),
        ("results_csv", output_root / "results.csv"),
        ("report_index", output_root / "report" / "index.md"),
        ("report_machine", output_root / "report" / "summary.json"),
        ("paper_build_manifest", paper_root / "generated" / "build_manifest.json"),
        ("figures_manifest", paper_root / "figs" / "figures_manifest.json"),
        ("macro_f1_chart", paper_root / "figs" / fig_name),
    ]
    if _is_cpu_submission(cfg):
        specs.extend(
            [
                ("eval_condition_E0", output_root / "eval" / "conditions" / "E0" / "summary.json"),
                ("eval_condition_E2", output_root / "eval" / "conditions" / "E2" / "summary.json"),
            ]
        )
        for seed in _cpu_seeds(cfg):
            specs.extend(
                [
                    (
                        f"filter_summary_seed_{seed}",
                        output_root / "filter" / f"seed_{seed}" / "vae_only" / "summary.json",
                    ),
                    (
                        f"quality_metrics_seed_{seed}",
                        output_root / "quality" / f"seed_{seed}" / "vae_only" / "quality_metrics.json",
                    ),
                ]
            )
    else:
        specs.extend(
            [
                ("eval_summary", output_root / "eval" / "summary.json"),
                ("quality_metrics", _quality_metrics_artifact_path(cfg, output_root)),
            ]
        )
    for i, raw in enumerate(extra):
        if isinstance(raw, str) and raw.strip():
            specs.append((f"extra_{i}", Path(raw)))
        elif isinstance(raw, dict):
            label = str(raw.get("name") or f"extra_{i}")
            p = raw.get("path")
            if p:
                specs.append((label, Path(str(p))))
    return specs


def run_bundle_stage(cfg: dict[str, Any]) -> dict[str, Any]:
    """Write ``bundle_manifest.json`` and optionally mirror artifacts into ``bundle/mirror/``."""
    bcfg = cfg.get("bundle", {})
    output_root = Path(cfg.get("paths", {}).get("output_root", "outputs"))
    paper_root = Path(cfg.get("paths", {}).get("paper_root", "paper"))
    bundle_root = resolve_bundle_root(cfg)
    manifest_path = bundle_root / "bundle_manifest.json"
    do_copy = bool(bcfg.get("copy", False))
    required = {str(x) for x in (bcfg.get("required") or [])}

    if bcfg.get("dry_run", False):
        return {
            "dry_run": True,
            "bundle_root": bundle_root.as_posix(),
            "manifest_path": manifest_path.as_posix(),
            "copy": do_copy,
        }

    specs = bundle_artifact_specs(cfg)
    entries: list[dict[str, Any]] = []
    missing_required: list[str] = []

    for name, path in specs:
        rec: dict[str, Any] = {"name": name, "path": path.as_posix()}
        if path.is_file():
            st = path.stat()
            rec["exists"] = True
            rec["bytes"] = int(st.st_size)
            rec["mtime_utc"] = datetime.fromtimestamp(st.st_mtime, tz=timezone.utc).isoformat()
        else:
            rec["exists"] = False
            rec["bytes"] = None
            if name in required:
                missing_required.append(name)
        entries.append(rec)

    bundle_root.mkdir(parents=True, exist_ok=True)

    copied: list[str] = []
    if do_copy:
        for _name, path in specs:
            if not path.is_file():
                continue
            dest = _mirror_path(bundle_root, output_root, paper_root, path)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, dest)
            copied.append(dest.as_posix())

    payload: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "bundle_root": bundle_root.as_posix(),
        "copy_performed": do_copy,
        "copied_paths": sorted(copied) if do_copy else [],
        "artifacts": entries,
        "n_present": sum(1 for e in entries if e.get("exists")),
        "n_total": len(entries),
        "missing_required": sorted(missing_required),
        "all_required_present": len(missing_required) == 0,
    }
    manifest_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")

    if missing_required and bcfg.get("fail_on_missing", False):
        raise FileNotFoundError(
            "Bundle required artifacts missing: "
            + ", ".join(missing_required)
            + ". Run earlier stages or relax bundle.required / bundle.fail_on_missing."
        )

    return {
        "dry_run": False,
        "bundle_root": bundle_root.as_posix(),
        "manifest_path": manifest_path.as_posix(),
        "copy": do_copy,
        "n_present": payload["n_present"],
        "n_total": payload["n_total"],
        "missing_required": payload["missing_required"],
    }
