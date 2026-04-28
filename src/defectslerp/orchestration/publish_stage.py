"""Write a canonical artifact manifest for repository / Zenodo-style handoff (paths only; no upload)."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from defectslerp.orchestration.complete_stage import resolve_complete_root
from defectslerp.orchestration.export_stage import resolve_export_dest_dir
from defectslerp.orchestration.gate_stage import resolve_gate_root
from defectslerp.orchestration.ledger_stage import resolve_ledger_file
from defectslerp.orchestration.provenance_stage import resolve_provenance_root
from defectslerp.orchestration.receipt_stage import resolve_receipt_file
from defectslerp.orchestration.release_stage import resolve_release_root
from defectslerp.orchestration.seal_stage import resolve_seal_root


def resolve_publish_root(cfg: dict[str, Any]) -> Path:
    """Directory for ``run_publish.json`` (default: ``<output_root>/publish``)."""
    pcfg = cfg.get("publish") or {}
    output_root = Path(cfg.get("paths", {}).get("output_root", "outputs"))
    rel = str(pcfg.get("out_dir", "publish")).strip() or "publish"
    bp = Path(rel)
    return bp if bp.is_absolute() else output_root / bp


def _receipt_nonempty(path: Path) -> bool:
    if not path.is_file():
        return False
    with path.open(encoding="utf-8") as fh:
        return any(line.strip() for line in fh)


def _gather_artifacts(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    output_root = Path(cfg.get("paths", {}).get("output_root", "outputs"))
    ecfg = cfg.get("export") or {}
    ex_man = str(ecfg.get("manifest_filename", "export_manifest.json")).strip() or "export_manifest.json"
    export_dest = resolve_export_dest_dir(cfg)

    scfg = cfg.get("seal") or {}
    seal_name = str(scfg.get("manifest_filename", "run_seal.json")).strip() or "run_seal.json"
    gcfg = cfg.get("gate") or {}
    gate_name = str(gcfg.get("manifest_filename", "run_gate.json")).strip() or "run_gate.json"

    specs: list[tuple[str, Path, str]] = [
        ("export_directory", export_dest, "dir"),
        ("export_manifest", export_dest / ex_man, "file"),
        ("seal_manifest", resolve_seal_root(cfg) / seal_name, "file"),
        ("gate_manifest", resolve_gate_root(cfg) / gate_name, "file"),
        ("receipt_log", resolve_receipt_file(cfg), "file"),
        ("complete_stamp", resolve_complete_root(cfg) / "run_complete.json", "file"),
        ("provenance", resolve_provenance_root(cfg) / "run_provenance.json", "file"),
        ("report_index", output_root / "report" / "index.md", "file"),
        ("report_summary", output_root / "report" / "summary.json", "file"),
        ("release_manifest", resolve_release_root(cfg) / "release_manifest.json", "file"),
        ("ledger_log", resolve_ledger_file(cfg), "file"),
    ]

    rows: list[dict[str, Any]] = []
    for aid, path, kind in specs:
        if kind == "dir":
            exists = path.is_dir()
            nbytes = None
        else:
            exists = path.is_file()
            nbytes = int(path.stat().st_size) if exists else None
        rows.append(
            {
                "id": aid,
                "path": path.resolve().as_posix(),
                "kind": kind,
                "exists": exists,
                "bytes": nbytes,
            }
        )
    return rows


def run_publish_stage(cfg: dict[str, Any]) -> dict[str, Any]:
    """Write ``run_publish.json`` listing handoff-related paths and presence."""
    pcfg = cfg.get("publish") or {}
    root = resolve_publish_root(cfg)
    out_name = str(pcfg.get("manifest_filename", "run_publish.json")).strip() or "run_publish.json"
    out_path = root / out_name
    strict = bool(pcfg.get("strict", False))
    require_receipt_nonempty = bool(pcfg.get("require_receipt_nonempty", True))

    if pcfg.get("dry_run", False):
        return {
            "dry_run": True,
            "manifest_path": out_path.as_posix(),
            "strict": strict,
        }

    artifacts = _gather_artifacts(cfg)
    n_present = sum(1 for a in artifacts if a["exists"])

    payload: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "config_seed": cfg.get("seed"),
        "tier": (cfg.get("experiment") or {}).get("tier"),
        "strict": strict,
        "artifacts": artifacts,
        "n_present": n_present,
        "n_total": len(artifacts),
    }

    if strict:
        by_id = {a["id"]: a for a in artifacts}
        problems: list[str] = []
        for key in ("export_manifest", "seal_manifest", "gate_manifest"):
            a = by_id.get(key)
            if not a or not a.get("exists"):
                problems.append(key)
        rec = by_id.get("receipt_log")
        if not rec or not rec.get("exists"):
            problems.append("receipt_log")
        elif require_receipt_nonempty and not _receipt_nonempty(Path(rec["path"])):
            problems.append("receipt_log_empty")
        if problems:
            raise RuntimeError(
                "Publish strict mode: missing or empty required artifact(s): "
                + ", ".join(problems)
                + ". Run the pipeline through `receipt` first."
            )

    root.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")

    return {
        "dry_run": False,
        "manifest_path": out_path.as_posix(),
        "n_present": n_present,
        "n_total": len(artifacts),
        "strict": strict,
    }
