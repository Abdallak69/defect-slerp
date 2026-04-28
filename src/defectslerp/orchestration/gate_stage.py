"""Post-seal readiness checks (export + seal + optional verify) for CI and humans."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from defectslerp.orchestration.export_stage import resolve_export_dest_dir
from defectslerp.orchestration.seal_stage import resolve_seal_root
from defectslerp.orchestration.verify_stage import resolve_verify_root


def resolve_gate_root(cfg: dict[str, Any]) -> Path:
    """Directory for ``run_gate.json`` (default: ``<output_root>/gate``)."""
    gcfg = cfg.get("gate") or {}
    output_root = Path(cfg.get("paths", {}).get("output_root", "outputs"))
    rel = str(gcfg.get("out_dir", "gate")).strip() or "gate"
    bp = Path(rel)
    return bp if bp.is_absolute() else output_root / bp


def _export_manifest_path(cfg: dict[str, Any]) -> Path:
    ecfg = cfg.get("export") or {}
    name = str(ecfg.get("manifest_filename", "export_manifest.json")).strip() or "export_manifest.json"
    return resolve_export_dest_dir(cfg) / name


def _seal_manifest_path(cfg: dict[str, Any]) -> Path:
    scfg = cfg.get("seal") or {}
    name = str(scfg.get("manifest_filename", "run_seal.json")).strip() or "run_seal.json"
    return resolve_seal_root(cfg) / name


def run_gate_stage(cfg: dict[str, Any]) -> dict[str, Any]:
    """Evaluate handoff readiness; write ``run_gate.json``. Raises when ``gate.strict`` and any check fails."""
    gcfg = cfg.get("gate") or {}
    gate_root = resolve_gate_root(cfg)
    out_name = str(gcfg.get("manifest_filename", "run_gate.json")).strip() or "run_gate.json"
    out_path = gate_root / out_name
    strict = bool(gcfg.get("strict", False))
    require_verify_pass = bool(gcfg.get("require_verify_pass", False))

    if gcfg.get("dry_run", False):
        return {
            "dry_run": True,
            "gate_path": out_path.as_posix(),
            "strict": strict,
        }

    checks: list[dict[str, Any]] = []

    exp_path = _export_manifest_path(cfg)
    exp_ok = exp_path.is_file()
    checks.append(
        {
            "id": "handoff:export_manifest",
            "ok": exp_ok,
            "path": exp_path.as_posix(),
            "detail": None if exp_ok else "missing_file",
        }
    )

    seal_path = _seal_manifest_path(cfg)
    seal_ok = seal_path.is_file()
    bundle_ok = False
    seal_detail: str | dict[str, Any] | None = None
    if seal_ok:
        try:
            sd = json.loads(seal_path.read_text(encoding="utf-8"))
            bsh = sd.get("bundle_sha256")
            nf = int(sd.get("n_files") or 0)
            bundle_ok = isinstance(bsh, str) and len(bsh) == 64 and nf >= 1
            seal_detail = None if bundle_ok else {"bundle_sha256_ok": bool(bsh), "n_files": nf}
        except (json.JSONDecodeError, OSError, TypeError, ValueError) as exc:
            seal_detail = str(exc)
            bundle_ok = False
    checks.append(
        {
            "id": "handoff:seal_manifest",
            "ok": seal_ok and bundle_ok,
            "path": seal_path.as_posix(),
            "detail": seal_detail,
        }
    )

    if require_verify_pass:
        vr_path = resolve_verify_root(cfg) / "verify_report.json"
        v_ok = False
        v_detail: Any = None
        if vr_path.is_file():
            try:
                vd = json.loads(vr_path.read_text(encoding="utf-8"))
                v_ok = bool(vd.get("pass"))
                v_detail = None if v_ok else "verify_report_pass_false"
            except (json.JSONDecodeError, OSError, TypeError) as exc:
                v_detail = str(exc)
        else:
            v_detail = "missing_file"
        checks.append(
            {
                "id": "ci:verify_pass",
                "ok": v_ok,
                "path": vr_path.as_posix(),
                "detail": v_detail,
            }
        )

    failed = [c for c in checks if not c.get("ok")]
    passed = len(failed) == 0

    payload: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "pass": passed,
        "strict": strict,
        "require_verify_pass": require_verify_pass,
        "checks": checks,
        "n_failed": len(failed),
    }

    gate_root.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")

    if strict and not passed:
        reasons = "; ".join(str(c.get("id")) for c in failed)
        raise RuntimeError(f"Gate failed ({len(failed)} check(s)): {reasons}")

    return {
        "dry_run": False,
        "pass": passed,
        "gate_path": out_path.as_posix(),
        "n_checks": len(checks),
        "n_failed": len(failed),
        "strict": strict,
    }
