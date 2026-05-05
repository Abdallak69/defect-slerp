"""Post-bundle validation: artifact presence + light semantic checks on eval outputs."""

from __future__ import annotations

import csv
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from defectslerp.orchestration.bundle_stage import bundle_artifact_specs, resolve_bundle_root


def resolve_verify_root(cfg: dict[str, Any]) -> Path:
    """Directory for ``verify_report.json`` (default: ``<output_root>/verify``)."""
    vcfg = cfg.get("verify") or {}
    output_root = Path(cfg.get("paths", {}).get("output_root", "outputs"))
    rel = str(vcfg.get("out_dir", "verify")).strip() or "verify"
    bp = Path(rel)
    return bp if bp.is_absolute() else output_root / bp


def _path_for_required_name(cfg: dict[str, Any], name: str) -> Path | None:
    if name == "bundle_manifest":
        return resolve_bundle_root(cfg) / "bundle_manifest.json"
    lookup = dict(bundle_artifact_specs(cfg))
    return lookup.get(name)


def _cpu_submission_enabled(cfg: dict[str, Any]) -> bool:
    vcfg = cfg.get("verify") or {}
    if bool(vcfg.get("cpu_submission", False)):
        return True
    exp = cfg.get("experiment") or {}
    conditions = {str(c).upper() for c in exp.get("conditions", [])}
    return str(exp.get("submission_mode", "")).strip().lower() in {
        "cpu_fallback",
        "pipeline_c_cpu",
    } or conditions == {"E0", "E2"}


def _mvp_seeds(cfg: dict[str, Any]) -> list[int]:
    exp = cfg.get("experiment") or {}
    data = cfg.get("data") or {}
    raw = exp.get("mvp_seeds") or data.get("seeds") or [cfg.get("seed", 42)]
    return [int(seed) for seed in raw]


def _read_json(path: Path) -> Any | None:
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _append_cpu_submission_checks(cfg: dict[str, Any], checks: list[dict[str, Any]]) -> None:
    """Add strict CPU fallback checks for the E0/E2 submission path."""
    output_root = Path(cfg.get("paths", {}).get("output_root", "outputs"))
    seeds = _mvp_seeds(cfg)
    expected_conditions = ["E0", "E2"]

    for condition in expected_conditions:
        path = output_root / "eval" / "conditions" / condition / "summary.json"
        payload = _read_json(path)
        present = isinstance(payload, dict)
        loaded = sorted(int(seed) for seed in (payload or {}).get("seeds_loaded", []))
        missing = sorted(int(seed) for seed in (payload or {}).get("seeds_missing", []))
        checks.append(
            {
                "id": f"cpu:condition_summary:{condition}",
                "ok": present and loaded == seeds and not missing,
                "path": path.as_posix(),
                "detail": {
                    "present": present,
                    "seeds_expected": seeds,
                    "seeds_loaded": loaded,
                    "seeds_missing": missing,
                },
            }
        )

    results_path = output_root / "results.csv"
    rows: list[dict[str, str]] = []
    if results_path.is_file():
        with results_path.open(encoding="utf-8", newline="") as fh:
            rows = [dict(row) for row in csv.DictReader(fh)]
    row_pairs = sorted((str(row.get("condition", "")), int(row.get("seed", -1))) for row in rows)
    expected_pairs = sorted((condition, seed) for condition in expected_conditions for seed in seeds)
    checks.append(
        {
            "id": "cpu:results_csv_e0_e2_only",
            "ok": row_pairs == expected_pairs,
            "path": results_path.as_posix(),
            "detail": {
                "rows": row_pairs,
                "expected": expected_pairs,
            },
        }
    )

    stats_path = output_root / "stats.json"
    stats = _read_json(stats_path)
    comparisons = (stats or {}).get("comparisons") if isinstance(stats, dict) else []
    e2_e0_ok = any(
        comp.get("high") == "E2"
        and comp.get("baseline") == "E0"
        and comp.get("status") == "ok"
        for comp in comparisons or []
    )
    no_e3 = all(comp.get("high") != "E3" and comp.get("baseline") != "E3" for comp in comparisons or [])
    checks.append(
        {
            "id": "cpu:stats_e2_vs_e0_only",
            "ok": bool(e2_e0_ok and no_e3),
            "path": stats_path.as_posix(),
            "detail": {
                "e2_vs_e0_ok": e2_e0_ok,
                "no_e3_comparisons": no_e3,
                "n_comparisons": len(comparisons or []),
            },
        }
    )

    for seed in seeds:
        filter_path = output_root / "filter" / f"seed_{seed}" / "vae_only" / "summary.json"
        filter_payload = _read_json(filter_path)
        filter_ok = isinstance(filter_payload, dict) and int(filter_payload.get("pass_count", 0)) > 0
        checks.append(
            {
                "id": f"cpu:filter_summary:seed_{seed}",
                "ok": filter_ok,
                "path": filter_path.as_posix(),
                "detail": {
                    "present": isinstance(filter_payload, dict),
                    "pass_count": (filter_payload or {}).get("pass_count"),
                    "filter_route": (filter_payload or {}).get("filter_route"),
                },
            }
        )

        quality_path = output_root / "quality" / f"seed_{seed}" / "vae_only" / "quality_metrics.json"
        quality_payload = _read_json(quality_path)
        quality_ok = (
            isinstance(quality_payload, dict)
            and int(quality_payload.get("n_synthetic", 0)) > 0
            and str(quality_payload.get("mode")) == "vae_only"
        )
        checks.append(
            {
                "id": f"cpu:quality_metrics:seed_{seed}",
                "ok": quality_ok,
                "path": quality_path.as_posix(),
                "detail": {
                    "present": isinstance(quality_payload, dict),
                    "mode": (quality_payload or {}).get("mode"),
                    "n_synthetic": (quality_payload or {}).get("n_synthetic"),
                },
            }
        )


def run_verify_stage(cfg: dict[str, Any]) -> dict[str, Any]:
    """Write ``verify_report.json`` and optionally fail when ``verify.strict``."""
    vcfg = cfg.get("verify") or {}
    verify_root = resolve_verify_root(cfg)
    report_path = verify_root / "verify_report.json"

    cpu_mode = _cpu_submission_enabled(cfg)
    default_required = (
        ("stats_json", "results_csv", "bundle_manifest")
        if cpu_mode
        else ("eval_summary", "stats_json", "results_csv", "bundle_manifest")
    )
    required = vcfg.get("required_names")
    if required is None:
        required = list(default_required)
    else:
        required = [str(x) for x in required]

    strict = bool(vcfg.get("strict", False))
    expect_agg = bool(vcfg.get("expect_eval_aggregate", True))

    if vcfg.get("dry_run", False):
        return {
            "dry_run": True,
            "report_path": report_path.as_posix(),
            "strict": strict,
            "required_names": required,
        }

    checks: list[dict[str, Any]] = []
    output_root = Path(cfg.get("paths", {}).get("output_root", "outputs"))

    for name in required:
        path = _path_for_required_name(cfg, name)
        ok = path is not None and path.is_file()
        checks.append(
            {
                "id": f"artifact:{name}",
                "ok": ok,
                "path": path.as_posix() if path is not None else None,
                "detail": None if ok else "missing_file",
            }
        )

    eval_path = output_root / "eval" / "summary.json"
    if eval_path.is_file() and not cpu_mode:
        try:
            ev = json.loads(eval_path.read_text(encoding="utf-8"))
            agg = ev.get("aggregate") or {}
            n_agg = int(agg.get("n") or 0)
            missing = ev.get("seeds_missing") or []
            agg_ok = not expect_agg or n_agg >= 1
            checks.append(
                {
                    "id": "semantic:eval_aggregate_nonempty",
                    "ok": agg_ok,
                    "path": eval_path.as_posix(),
                    "detail": {"aggregate_n": n_agg, "expect_eval_aggregate": expect_agg},
                }
            )
            if bool(vcfg.get("expect_no_missing_seeds", False)):
                seed_ok = len(missing) == 0
                checks.append(
                    {
                        "id": "semantic:eval_no_missing_seeds",
                        "ok": seed_ok,
                        "path": eval_path.as_posix(),
                        "detail": {"seeds_missing": missing},
                    }
                )
        except (json.JSONDecodeError, OSError, TypeError, ValueError) as exc:
            checks.append(
                {
                    "id": "semantic:eval_readable",
                    "ok": False,
                    "path": eval_path.as_posix(),
                    "detail": str(exc),
                }
            )

    bundle_man = resolve_bundle_root(cfg) / "bundle_manifest.json"
    if bundle_man.is_file():
        try:
            bm = json.loads(bundle_man.read_text(encoding="utf-8"))
            np_ = int(bm.get("n_present") or 0)
            nt = int(bm.get("n_total") or 0)
            miss_req = bm.get("missing_required") or []
            bundle_ok = len(miss_req) == 0 and np_ > 0
            checks.append(
                {
                    "id": "semantic:bundle_manifest_consistent",
                    "ok": bundle_ok,
                    "path": bundle_man.as_posix(),
                    "detail": {"n_present": np_, "n_total": nt, "missing_required": miss_req},
                }
            )
        except (json.JSONDecodeError, OSError) as exc:
            checks.append(
                {
                    "id": "semantic:bundle_manifest_readable",
                    "ok": False,
                    "path": bundle_man.as_posix(),
                    "detail": str(exc),
                }
            )

    if cpu_mode:
        _append_cpu_submission_checks(cfg, checks)

    failed = [c for c in checks if not c.get("ok")]
    passed = len(failed) == 0

    payload: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "pass": passed,
        "strict": strict,
        "required_names": required,
        "checks": checks,
        "n_failed": len(failed),
    }
    verify_root.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")

    if strict and not passed:
        reasons = "; ".join(f"{c['id']}" for c in failed)
        raise RuntimeError(f"Verify failed ({len(failed)} check(s)): {reasons}")

    return {
        "dry_run": False,
        "pass": passed,
        "report_path": report_path.as_posix(),
        "n_checks": len(checks),
        "n_failed": len(failed),
        "strict": strict,
    }
