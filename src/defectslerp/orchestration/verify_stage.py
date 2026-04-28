"""Post-bundle validation: artifact presence + light semantic checks on eval outputs."""

from __future__ import annotations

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


def run_verify_stage(cfg: dict[str, Any]) -> dict[str, Any]:
    """Write ``verify_report.json`` and optionally fail when ``verify.strict``."""
    vcfg = cfg.get("verify") or {}
    verify_root = resolve_verify_root(cfg)
    report_path = verify_root / "verify_report.json"

    default_required = ("eval_summary", "stats_json", "results_csv", "bundle_manifest")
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
    if eval_path.is_file():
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
