"""Consolidate key run artifacts into a single report under ``outputs/report/``."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from defectslerp.orchestration.archive_stage import resolve_archive_root
from defectslerp.orchestration.bundle_stage import resolve_bundle_root
from defectslerp.orchestration.closeout_stage import resolve_closeout_root
from defectslerp.orchestration.complete_stage import resolve_complete_root
from defectslerp.orchestration.digest_stage import resolve_digest_root
from defectslerp.orchestration.export_stage import resolve_export_dest_dir
from defectslerp.orchestration.finish_stage import resolve_finish_root
from defectslerp.orchestration.gate_stage import resolve_gate_root
from defectslerp.orchestration.handoff_stage import resolve_handoff_root
from defectslerp.orchestration.index_stage import resolve_index_root
from defectslerp.orchestration.ledger_stage import resolve_ledger_file
from defectslerp.orchestration.pack_stage import resolve_pack_root
from defectslerp.orchestration.provenance_stage import resolve_provenance_root
from defectslerp.orchestration.publish_stage import resolve_publish_root
from defectslerp.orchestration.receipt_stage import resolve_receipt_file
from defectslerp.orchestration.release_stage import resolve_release_root
from defectslerp.orchestration.seal_stage import resolve_seal_root
from defectslerp.orchestration.snapshot_stage import resolve_snapshot_root
from defectslerp.orchestration.verify_stage import resolve_verify_root
from defectslerp.orchestration.witness_stage import resolve_witness_root


def _read_json(path: Path) -> Any | None:
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _rel(p: Path, base: Path) -> str:
    try:
        return p.resolve().relative_to(base.resolve()).as_posix()
    except ValueError:
        return p.as_posix()


def run_report_stage(cfg: dict[str, Any]) -> dict[str, Any]:
    """Write ``index.md`` and ``summary.json`` with pointers to eval, filter, and paper outputs."""
    rep_cfg = cfg.get("report", {})
    output_root = Path(cfg.get("paths", {}).get("output_root", "outputs"))
    paper_root = Path(cfg.get("paths", {}).get("paper_root", "paper"))
    report_dir = output_root / "report"

    if rep_cfg.get("dry_run", False):
        return {
            "dry_run": True,
            "out_dir": report_dir.as_posix(),
        }

    report_dir.mkdir(parents=True, exist_ok=True)
    now = datetime.now(timezone.utc).isoformat()

    eval_path = output_root / "eval" / "summary.json"
    eval_data = _read_json(eval_path)

    filter_glob = list(output_root.glob("filter/seed_*/summary.json"))
    filter_data = _read_json(filter_glob[0]) if filter_glob else None
    filter_path = filter_glob[0] if filter_glob else None

    paper_manifest = paper_root / "generated" / "build_manifest.json"
    paper_data = _read_json(paper_manifest)

    run_manifest = output_root / "manifest.json"
    run_data = _read_json(run_manifest)

    stats_json = output_root / "stats.json"
    results_csv = output_root / "results.csv"
    stats_data = _read_json(stats_json)
    figs_manifest = paper_root / "figs" / "figures_manifest.json"
    figs_data = _read_json(figs_manifest)
    bundle_manifest = resolve_bundle_root(cfg) / "bundle_manifest.json"
    bundle_data = _read_json(bundle_manifest)
    verify_report = resolve_verify_root(cfg) / "verify_report.json"
    verify_data = _read_json(verify_report)
    archive_manifest = resolve_archive_root(cfg) / "archive_manifest.json"
    archive_data = _read_json(archive_manifest)
    release_manifest_p = resolve_release_root(cfg) / "release_manifest.json"
    release_data = _read_json(release_manifest_p)
    ledger_file = resolve_ledger_file(cfg)
    ledger_nlines = 0
    if ledger_file.is_file():
        with ledger_file.open(encoding="utf-8") as fh:
            ledger_nlines = sum(1 for line in fh if line.strip())

    stamp_path = resolve_complete_root(cfg) / "run_complete.json"
    stamp_data = _read_json(stamp_path)
    prov_path = resolve_provenance_root(cfg) / "run_provenance.json"
    prov_data = _read_json(prov_path)
    ecfg_export = cfg.get("export") or {}
    ex_man = str(ecfg_export.get("manifest_filename", "export_manifest.json")).strip() or "export_manifest.json"
    export_manifest_p = resolve_export_dest_dir(cfg) / ex_man
    export_data = _read_json(export_manifest_p)

    scfg_seal = cfg.get("seal") or {}
    seal_name = str(scfg_seal.get("manifest_filename", "run_seal.json")).strip() or "run_seal.json"
    seal_manifest_p = resolve_seal_root(cfg) / seal_name
    seal_data = _read_json(seal_manifest_p)

    gcfg_gate = cfg.get("gate") or {}
    gate_name = str(gcfg_gate.get("manifest_filename", "run_gate.json")).strip() or "run_gate.json"
    gate_manifest_p = resolve_gate_root(cfg) / gate_name
    gate_data = _read_json(gate_manifest_p)

    receipt_file = resolve_receipt_file(cfg)
    receipt_nlines = 0
    if receipt_file.is_file():
        with receipt_file.open(encoding="utf-8") as fh:
            receipt_nlines = sum(1 for line in fh if line.strip())

    pcfg_pub = cfg.get("publish") or {}
    pub_name = str(pcfg_pub.get("manifest_filename", "run_publish.json")).strip() or "run_publish.json"
    publish_manifest_p = resolve_publish_root(cfg) / pub_name
    publish_data = _read_json(publish_manifest_p)

    coco = cfg.get("closeout") or {}
    co_name = str(coco.get("manifest_filename", "run_closeout.json")).strip() or "run_closeout.json"
    closeout_manifest_p = resolve_closeout_root(cfg) / co_name
    closeout_data = _read_json(closeout_manifest_p)

    snap_root = resolve_snapshot_root(cfg)
    snap_manifest_p: Path | None = None
    snap_data = None
    snap_mname = str((cfg.get("snapshot") or {}).get("manifest_filename", "snapshot_manifest.json")).strip()
    snap_mname = snap_mname or "snapshot_manifest.json"
    snap_candidates = sorted(
        (p for p in snap_root.glob(f"*/{snap_mname}") if p.is_file()),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if snap_candidates:
        snap_manifest_p = snap_candidates[0]
        snap_data = _read_json(snap_manifest_p)

    pcfg_pack = cfg.get("pack") or {}
    pack_man_name = str(pcfg_pack.get("manifest_filename", "run_pack.json")).strip() or "run_pack.json"
    pack_manifest_p = resolve_pack_root(cfg) / pack_man_name
    pack_data = _read_json(pack_manifest_p)

    hcfg = cfg.get("handoff") or {}
    ho_sub = str(hcfg.get("subdir", "latest")).strip() or "latest"
    ho_man = str(hcfg.get("manifest_filename", "handoff_manifest.json")).strip() or "handoff_manifest.json"
    handoff_manifest_p = resolve_handoff_root(cfg) / ho_sub / ho_man
    handoff_data = _read_json(handoff_manifest_p)

    wcfg_rep = cfg.get("witness") or {}
    w_man = str(wcfg_rep.get("manifest_filename", "run_witness.json")).strip() or "run_witness.json"
    witness_manifest_p = resolve_witness_root(cfg) / w_man
    witness_data = _read_json(witness_manifest_p)

    fcfg_rep = cfg.get("finish") or {}
    f_man = str(fcfg_rep.get("manifest_filename", "run_finish.json")).strip() or "run_finish.json"
    finish_manifest_p = resolve_finish_root(cfg) / f_man
    finish_data = _read_json(finish_manifest_p)

    icfg_rep = cfg.get("index") or {}
    i_man = str(icfg_rep.get("manifest_filename", "run_index.json")).strip() or "run_index.json"
    index_manifest_p = resolve_index_root(cfg) / i_man
    index_data = _read_json(index_manifest_p)

    dcfg_rep = cfg.get("digest") or {}
    d_man = str(dcfg_rep.get("manifest_filename", "run_digest.json")).strip() or "run_digest.json"
    digest_manifest_p = resolve_digest_root(cfg) / d_man
    digest_data = _read_json(digest_manifest_p)

    lines: list[str] = [
        "# Defect SLERP run report",
        "",
        f"_Generated (UTC): {now}_",
        "",
        "## Configuration snapshot",
        "",
        f"- **Config seed:** {cfg.get('seed', '—')}",
        f"- **Tier:** {cfg.get('experiment', {}).get('tier', '—')}",
        f"- **MVP seeds:** {cfg.get('experiment', {}).get('mvp_seeds', [])}",
        "",
        "## Evaluation",
        "",
    ]
    if eval_data is not None:
        agg = eval_data.get("aggregate", {})
        lines.append(
            f"- **Macro-F1 (mean ± std):** {float(agg.get('macro_f1_mean', 0)):.4f} "
            f"± {float(agg.get('macro_f1_std', 0)):.4f} (n={agg.get('n', 0)})"
        )
        miss = eval_data.get("seeds_missing") or []
        if miss:
            lines.append(f"- **Missing classify metrics for seeds:** {miss}")
        lines.append(f"- **Source:** `{_rel(eval_path, output_root)}`")
    else:
        lines.append("_No `eval/summary.json` — run `make evaluate`._")
    lines.extend(["", "## Filter", ""])
    if filter_data is not None and filter_path is not None:
        lines.append(f"- **Pass rate:** {float(filter_data.get('pass_rate', 0)):.4f}")
        lines.append(f"- **Source:** `{_rel(filter_path, output_root)}`")
    else:
        lines.append("_No filter `summary.json` found._")
    lines.extend(["", "## Paper build", ""])
    if paper_data is not None:
        nart = len(paper_data.get("artifacts", []))
        lines.append(f"- **Manifest:** `{_rel(paper_manifest, paper_root)}` ({nart} artifacts)")
        if not paper_data.get("eval_summary_loaded"):
            lines.append("- _Eval summary was not present at paper build time._")
    else:
        lines.append("_No `paper/generated/build_manifest.json` — run `make paper`._")
    lines.extend(["", "## Stats rollup", ""])
    if stats_data is not None:
        lines.append(f"- **`stats.json`:** `{_rel(stats_json, output_root)}`")
        ncmp = len(stats_data.get("comparisons") or [])
        lines.append(f"- **Paired comparisons computed:** {ncmp}")
    elif results_csv.is_file():
        lines.append(
            f"- **`results.csv`:** `{_rel(results_csv, output_root)}` (_stats.json not found; run `make stats`._)"
        )
    else:
        lines.append("_No `stats.json` / `results.csv` — run `make stats` after `evaluate`._")
    lines.extend(["", "## Figures", ""])
    if figs_data is not None:
        ch = (figs_data.get("chart") or {}).get("out_path", "—")
        lines.append(f"- **Manifest:** `{_rel(figs_manifest, paper_root)}`")
        lines.append(f"- **Macro-F1 chart:** `{ch}`")
    else:
        lines.append("_No `paper/figs/figures_manifest.json` — run `make figures` (after `make stats`)._")
    lines.extend(["", "## Bundle", ""])
    if bundle_data is not None:
        np_ = bundle_data.get("n_present")
        nt = bundle_data.get("n_total")
        lines.append(f"- **Manifest:** `{_rel(bundle_manifest, output_root)}` ({np_}/{nt} artifacts present)")
        if bundle_data.get("copy_performed"):
            lines.append("- **Mirror copy:** `bundle/mirror/`")
    else:
        lines.append("_No bundle manifest — run `make bundle` (after figures/stats)._")
    lines.extend(["", "## Verify", ""])
    if verify_data is not None:
        pf = "PASS" if verify_data.get("pass") else "FAIL"
        nf = verify_data.get("n_failed", 0)
        lines.append(f"- **Status:** {pf} ({nf} failed checks)")
        lines.append(f"- **Report:** `{_rel(verify_report, output_root)}`")
    else:
        lines.append("_No verify report — run `make verify` (after `make bundle`)._")
    lines.extend(["", "## Archive", ""])
    if archive_data is not None:
        zp = archive_data.get("zip_path", "—")
        nf = archive_data.get("n_files", 0)
        mm = "yes" if archive_data.get("prefer_mirror_used") else "no"
        lines.append(f"- **Latest zip:** `{zp}` ({nf} files, mirror={mm})")
        lines.append(f"- **Manifest:** `{_rel(archive_manifest, output_root)}`")
    else:
        lines.append("_No archive manifest — run `make archive` (after verify/bundle)._")
    lines.extend(["", "## Release", ""])
    if release_data is not None:
        short_sha = (release_data.get("sha256") or "")[:12]
        lines.append(f"- **SHA-256 (prefix):** `{short_sha}…`")
        gr = release_data.get("git_revision")
        if gr:
            lines.append(f"- **Git revision:** `{gr[:12]}…`")
        lines.append(f"- **Manifest:** `{_rel(release_manifest_p, output_root)}`")
    else:
        lines.append("_No release manifest — run `make release` (after `make archive`)._")
    lines.extend(["", "## Ledger", ""])
    if ledger_nlines > 0:
        lines.append(f"- **Append-only log:** `{_rel(ledger_file, output_root)}` ({ledger_nlines} row(s))")
    else:
        lines.append("_No ledger rows yet — run `make ledger` after `make release`._")
    lines.extend(["", "## Complete", ""])
    if stamp_data is not None:
        na = stamp_data.get("n_artifacts_present", "—")
        lines.append(f"- **Run stamp:** `{_rel(stamp_path, output_root)}` ({na} tracked artifacts present)")
        vp = stamp_data.get("verify_pass")
        if vp is not None:
            lines.append(f"- **Last verify pass:** {vp}")
    else:
        lines.append("_No run stamp — run `make complete` after `make ledger`._")
    lines.extend(["", "## Provenance", ""])
    if prov_data is not None:
        nlines = len(prov_data.get("pip_freeze") or [])
        tv = prov_data.get("torch_version")
        extra = f", torch={tv}" if tv else ""
        lines.append(f"- **Environment log:** `{_rel(prov_path, output_root)}` ({nlines} pip lines{extra})")
    else:
        lines.append("_No provenance manifest — run `make provenance` after `make complete`._")
    lines.extend(["", "## Export", ""])
    if export_data is not None:
        dd = export_data.get("dest_dir", "—")
        nf = export_data.get("n_files", 0)
        lines.append(f"- **Handoff folder:** `{dd}` ({nf} file(s) + manifest)")
        lines.append(f"- **Manifest:** `{_rel(export_manifest_p, output_root)}`")
    else:
        lines.append("_No export manifest — run `make export` after `make provenance`._")
    lines.extend(["", "## Seal", ""])
    if seal_data is not None:
        bsh = seal_data.get("bundle_sha256", "—")
        nf = seal_data.get("n_files", 0)
        lines.append(f"- **Bundle digest:** `{bsh}` ({nf} file(s) under export handoff)")
        lines.append(f"- **Manifest:** `{_rel(seal_manifest_p, output_root)}`")
    else:
        lines.append("_No seal manifest — run `make seal` after `make export`._")
    lines.extend(["", "## Gate", ""])
    if gate_data is not None:
        gp = gate_data.get("pass")
        nf = gate_data.get("n_failed", 0)
        lines.append(f"- **Readiness:** `{'PASS' if gp else 'FAIL'}` ({nf} failed check(s))")
        lines.append(f"- **Manifest:** `{_rel(gate_manifest_p, output_root)}`")
    else:
        lines.append("_No gate manifest — run `make gate` after `make seal`._")
    lines.extend(["", "## Receipt", ""])
    if receipt_nlines > 0:
        lines.append(f"- **Append-only log:** `{_rel(receipt_file, output_root)}` ({receipt_nlines} row(s))")
    else:
        lines.append("_No receipt rows yet — run `make receipt` after a passing `make gate`._")
    lines.extend(["", "## Publish", ""])
    if publish_data is not None:
        npub = publish_data.get("n_present", "—")
        nt = publish_data.get("n_total", "—")
        lines.append(f"- **Catalog:** `{npub}/{nt}` artifact paths recorded")
        lines.append(f"- **Manifest:** `{_rel(publish_manifest_p, output_root)}`")
    else:
        lines.append("_No publish manifest — run `make publish` after `make receipt`._")
    lines.extend(["", "## Closeout", ""])
    if closeout_data is not None:
        cc = closeout_data.get("catalog_complete")
        cc_s = "true" if cc is True else ("false" if cc is False else "—")
        lines.append(f"- **Terminal stamp:** `{_rel(closeout_manifest_p, output_root)}` (catalog_complete={cc_s})")
    else:
        lines.append("_No closeout manifest — run `make closeout` after `make publish`._")
    lines.extend(["", "## Snapshot", ""])
    if snap_data is not None and snap_manifest_p is not None:
        dd = snap_data.get("dest_dir", "—")
        nf = snap_data.get("n_files", 0)
        lines.append(f"- **Bundle folder:** `{dd}` ({nf} copied file(s) + manifest)")
        lines.append(f"- **Manifest:** `{_rel(snap_manifest_p, output_root)}`")
    else:
        lines.append("_No snapshot bundle — run `make snapshot` after `make closeout`._")
    lines.extend(["", "## Pack", ""])
    if pack_data is not None:
        zp = pack_data.get("zip_path", "—")
        sh = (pack_data.get("sha256") or "")[:12]
        nm = pack_data.get("n_zip_members", "—")
        lines.append(f"- **Zip:** `{zp}` ({nm} member(s), SHA-256 `{sh}…`)")
        lines.append(f"- **Manifest:** `{_rel(pack_manifest_p, output_root)}`")
    else:
        lines.append("_No pack manifest — run `make pack` after `make snapshot`._")
    lines.extend(["", "## Handoff", ""])
    if handoff_data is not None:
        dd = handoff_data.get("dest_dir", "—")
        nf = handoff_data.get("n_files", 0)
        lines.append(f"- **Stable folder:** `{dd}` ({nf} file(s) + manifest)")
        lines.append(f"- **Manifest:** `{_rel(handoff_manifest_p, output_root)}`")
    else:
        lines.append("_No handoff bundle — run `make handoff` after `make pack`._")
    lines.extend(["", "## Witness", ""])
    if witness_data is not None:
        bv = witness_data.get("bundle_sha256_verified")
        bv_s = "true" if bv is True else ("false" if bv is False else "—")
        lines.append(f"- **Post-handoff record:** `{_rel(witness_manifest_p, output_root)}` (bundle_sha256_verified={bv_s})")
    else:
        lines.append("_No witness manifest — run `make witness` after `make handoff`._")
    lines.extend(["", "## Finish", ""])
    if finish_data is not None:
        st = finish_data.get("status", "—")
        lines.append(f"- **Pipeline status:** `{st}`")
        lines.append(f"- **Manifest:** `{_rel(finish_manifest_p, output_root)}`")
    else:
        lines.append("_No finish manifest — run `make finish` after `make witness`._")
    lines.extend(["", "## Index", ""])
    if index_data is not None:
        jl_name = str(icfg_rep.get("jsonl_filename", "runs_index.jsonl")).strip() or "runs_index.jsonl"
        index_jsonl_p = resolve_index_root(cfg) / jl_name
        lines.append(f"- **Run catalog:** `{_rel(index_jsonl_p, output_root)}` (append-only JSONL)")
        lines.append(f"- **Manifest:** `{_rel(index_manifest_p, output_root)}`")
    else:
        lines.append("_No index manifest — run `make index` after `make finish`._")
    lines.extend(["", "## Digest", ""])
    if digest_data is not None:
        agg = digest_data.get("aggregate_sha256", "—")
        sh = str(agg)[:16] if agg != "—" else "—"
        lines.append(f"- **Aggregate SHA-256 (tail manifests):** `{sh}…`")
        lines.append(f"- **Manifest:** `{_rel(digest_manifest_p, output_root)}`")
    else:
        lines.append("_No digest manifest — run `make digest` after `make index`._")
    lines.extend(
        [
            "",
            "## Run manifest",
            "",
        ]
    )
    if run_data is not None:
        lines.append(f"- **Path:** `{_rel(run_manifest, output_root)}`")
    else:
        lines.append("_No `outputs/manifest.json` (unusual; every CLI run should write it)._")

    index_path = report_dir / "index.md"
    index_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    machine = {
        "generated_at_utc": now,
        "config_seed": cfg.get("seed"),
        "eval_summary_path": str(eval_path) if eval_data is not None else None,
        "filter_summary_path": str(filter_path) if filter_path is not None else None,
        "paper_manifest_path": str(paper_manifest) if paper_data is not None else None,
        "run_manifest_path": str(run_manifest) if run_data is not None else None,
        "eval_summary_loaded": eval_data is not None,
        "stats_json_path": str(stats_json) if stats_data is not None else None,
        "results_csv_path": str(results_csv) if results_csv.is_file() else None,
        "figures_manifest_path": str(figs_manifest) if figs_data is not None else None,
        "bundle_manifest_path": str(bundle_manifest) if bundle_data is not None else None,
        "verify_report_path": str(verify_report) if verify_data is not None else None,
        "archive_manifest_path": str(archive_manifest) if archive_data is not None else None,
        "release_manifest_path": str(release_manifest_p) if release_data is not None else None,
        "ledger_path": str(ledger_file) if ledger_nlines > 0 else None,
        "complete_stamp_path": str(stamp_path) if stamp_data is not None else None,
        "provenance_manifest_path": str(prov_path) if prov_data is not None else None,
        "export_manifest_path": str(export_manifest_p) if export_data is not None else None,
        "seal_manifest_path": str(seal_manifest_p) if seal_data is not None else None,
        "gate_manifest_path": str(gate_manifest_p) if gate_data is not None else None,
        "receipt_path": str(receipt_file) if receipt_nlines > 0 else None,
        "publish_manifest_path": str(publish_manifest_p) if publish_data is not None else None,
        "closeout_manifest_path": str(closeout_manifest_p) if closeout_data is not None else None,
        "snapshot_manifest_path": str(snap_manifest_p) if snap_data is not None else None,
        "pack_manifest_path": str(pack_manifest_p) if pack_data is not None else None,
        "handoff_manifest_path": str(handoff_manifest_p) if handoff_data is not None else None,
        "witness_manifest_path": str(witness_manifest_p) if witness_data is not None else None,
        "finish_manifest_path": str(finish_manifest_p) if finish_data is not None else None,
        "index_manifest_path": str(index_manifest_p) if index_data is not None else None,
        "digest_manifest_path": str(digest_manifest_p) if digest_data is not None else None,
    }
    summary_path = report_dir / "summary.json"
    summary_path.write_text(json.dumps(machine, indent=2, sort_keys=True), encoding="utf-8")

    return {
        "dry_run": False,
        "out_dir": report_dir.as_posix(),
        "index_path": index_path.as_posix(),
        "summary_path": summary_path.as_posix(),
        "eval_present": eval_data is not None,
        "paper_manifest_present": paper_data is not None,
    }
