"""Write a final run stamp and artifact snapshot (after ledger)."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from defectslerp.orchestration.archive_stage import resolve_archive_root
from defectslerp.orchestration.bundle_stage import resolve_bundle_root
from defectslerp.orchestration.ledger_stage import resolve_ledger_file
from defectslerp.orchestration.release_stage import resolve_release_root
from defectslerp.orchestration.verify_stage import resolve_verify_root


def resolve_complete_root(cfg: dict[str, Any]) -> Path:
    """Directory for ``run_complete.json`` (default: ``<output_root>/complete``)."""
    ccfg = cfg.get("complete") or {}
    output_root = Path(cfg.get("paths", {}).get("output_root", "outputs"))
    rel = str(ccfg.get("out_dir", "complete")).strip() or "complete"
    bp = Path(rel)
    return bp if bp.is_absolute() else output_root / bp


def _exists(p: Path) -> bool:
    return p.is_file()


def _is_cpu_submission(cfg: dict[str, Any]) -> bool:
    verify_cfg = cfg.get("verify") or {}
    exp_cfg = cfg.get("experiment") or {}
    conditions = {str(condition).upper() for condition in exp_cfg.get("conditions", [])}
    mode = str(exp_cfg.get("submission_mode", "")).strip().lower()
    return bool(verify_cfg.get("cpu_submission", False)) or mode in {
        "cpu_fallback",
        "pipeline_c_cpu",
    } or conditions == {"E0", "E2"}


def run_complete_stage(cfg: dict[str, Any]) -> dict[str, Any]:
    """Write ``run_complete.json`` with timestamps and a compact artifact presence map."""
    ccfg = cfg.get("complete") or {}
    output_root = Path(cfg.get("paths", {}).get("output_root", "outputs"))
    paper_root = Path(cfg.get("paths", {}).get("paper_root", "paper"))
    complete_root = resolve_complete_root(cfg)
    stamp_path = complete_root / "run_complete.json"

    if ccfg.get("dry_run", False):
        return {
            "dry_run": True,
            "stamp_path": stamp_path.as_posix(),
        }

    fig_name = str(cfg.get("figures", {}).get("macro_f1_chart_filename", "macro_f1_by_condition.png"))

    artifacts: dict[str, bool] = {
        "quality_summary": _exists(output_root / "quality" / "summary.json"),
        "stats_json": _exists(output_root / "stats.json"),
        "results_csv": _exists(output_root / "results.csv"),
        "report_index": _exists(output_root / "report" / "index.md"),
        "paper_build_manifest": _exists(paper_root / "generated" / "build_manifest.json"),
        "figures_manifest": _exists(paper_root / "figs" / "figures_manifest.json"),
        "macro_f1_chart": _exists(paper_root / "figs" / fig_name),
        "bundle_manifest": _exists(resolve_bundle_root(cfg) / "bundle_manifest.json"),
        "verify_report": _exists(resolve_verify_root(cfg) / "verify_report.json"),
        "archive_manifest": _exists(resolve_archive_root(cfg) / "archive_manifest.json"),
        "release_manifest": _exists(resolve_release_root(cfg) / "release_manifest.json"),
    }
    if _is_cpu_submission(cfg):
        artifacts.update(
            {
                "eval_condition_E0_summary": _exists(
                    output_root / "eval" / "conditions" / "E0" / "summary.json"
                ),
                "eval_condition_E2_summary": _exists(
                    output_root / "eval" / "conditions" / "E2" / "summary.json"
                ),
            }
        )
    else:
        artifacts["eval_summary"] = _exists(output_root / "eval" / "summary.json")

    verify_pass: bool | None = None
    vr = resolve_verify_root(cfg) / "verify_report.json"
    if vr.is_file():
        try:
            vd = json.loads(vr.read_text(encoding="utf-8"))
            verify_pass = bool(vd.get("pass")) if "pass" in vd else None
        except (json.JSONDecodeError, OSError):
            verify_pass = None

    release_sha256_prefix: str | None = None
    rm = resolve_release_root(cfg) / "release_manifest.json"
    if rm.is_file():
        try:
            rd = json.loads(rm.read_text(encoding="utf-8"))
            sha = rd.get("sha256")
            if isinstance(sha, str) and len(sha) >= 12:
                release_sha256_prefix = sha[:12]
        except (json.JSONDecodeError, OSError, TypeError):
            pass

    ledger_file = resolve_ledger_file(cfg)
    ledger_rows = 0
    if ledger_file.is_file():
        with ledger_file.open(encoding="utf-8") as fh:
            ledger_rows = sum(1 for line in fh if line.strip())

    payload: dict[str, Any] = {
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "output_root": output_root.as_posix(),
        "paper_root": paper_root.as_posix(),
        "tier": (cfg.get("experiment") or {}).get("tier"),
        "config_seed": cfg.get("seed"),
        "artifacts_present": artifacts,
        "n_artifacts_present": sum(1 for v in artifacts.values() if v),
        "n_artifacts_total": len(artifacts),
        "verify_pass": verify_pass,
        "release_sha256_prefix": release_sha256_prefix,
        "ledger_rows": ledger_rows,
    }

    complete_root.mkdir(parents=True, exist_ok=True)
    stamp_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")

    return {
        "dry_run": False,
        "stamp_path": stamp_path.as_posix(),
        "n_artifacts_present": payload["n_artifacts_present"],
        "n_artifacts_total": payload["n_artifacts_total"],
        "verify_pass": verify_pass,
        "ledger_rows": ledger_rows,
    }
