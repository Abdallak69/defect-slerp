"""Consolidate key run artifacts into a single report under ``outputs/report/``."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from defectslerp.orchestration.ack_stage import resolve_ack_root
from defectslerp.orchestration.archive_stage import resolve_archive_root
from defectslerp.orchestration.attest_stage import resolve_attest_root
from defectslerp.orchestration.belay_stage import resolve_belay_root
from defectslerp.orchestration.bundle_stage import resolve_bundle_root
from defectslerp.orchestration.buoy_stage import resolve_buoy_root
from defectslerp.orchestration.certify_stage import resolve_certify_root
from defectslerp.orchestration.cleat_stage import resolve_cleat_root
from defectslerp.orchestration.closeout_stage import resolve_closeout_root
from defectslerp.orchestration.complete_stage import resolve_complete_root
from defectslerp.orchestration.digest_stage import resolve_digest_root
from defectslerp.orchestration.dock_stage import resolve_dock_root
from defectslerp.orchestration.emit_stage import resolve_emit_root
from defectslerp.orchestration.enroll_stage import resolve_enroll_root
from defectslerp.orchestration.export_stage import resolve_export_dest_dir
from defectslerp.orchestration.finish_stage import resolve_finish_root
from defectslerp.orchestration.gate_stage import resolve_gate_root
from defectslerp.orchestration.handoff_stage import resolve_handoff_root
from defectslerp.orchestration.haul_stage import resolve_haul_root
from defectslerp.orchestration.index_stage import resolve_index_root
from defectslerp.orchestration.ledger_stage import resolve_ledger_file
from defectslerp.orchestration.lock_stage import resolve_lock_root
from defectslerp.orchestration.moor_stage import resolve_moor_root
from defectslerp.orchestration.pack_stage import resolve_pack_root
from defectslerp.orchestration.pin_stage import resolve_pin_root
from defectslerp.orchestration.provenance_stage import resolve_provenance_root
from defectslerp.orchestration.publish_stage import resolve_publish_root
from defectslerp.orchestration.quality_stage import resolve_quality_output_dir
from defectslerp.orchestration.ratify_stage import resolve_ratify_root
from defectslerp.orchestration.receipt_stage import resolve_receipt_file
from defectslerp.orchestration.reeve_stage import resolve_reeve_root
from defectslerp.orchestration.register_stage import resolve_register_root
from defectslerp.orchestration.relay_stage import resolve_relay_root
from defectslerp.orchestration.release_stage import resolve_release_root
from defectslerp.orchestration.seal_stage import resolve_seal_root
from defectslerp.orchestration.snapshot_stage import resolve_snapshot_root
from defectslerp.orchestration.verify_stage import resolve_verify_root
from defectslerp.orchestration.vouch_stage import resolve_vouch_root
from defectslerp.orchestration.warp_stage import resolve_warp_root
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


def _is_cpu_submission(cfg: dict[str, Any]) -> bool:
    exp = cfg.get("experiment") or {}
    raw = str(exp.get("submission_mode", "")).strip().lower()
    conditions = {str(c).upper() for c in exp.get("conditions", [])}
    return raw in {"cpu_fallback", "pipeline_c_cpu"} or conditions == {"E0", "E2"}


def _cpu_seeds(cfg: dict[str, Any]) -> list[int]:
    exp = cfg.get("experiment") or {}
    data = cfg.get("data") or {}
    raw = exp.get("mvp_seeds") or data.get("seeds") or [cfg.get("seed", 42)]
    return [int(seed) for seed in raw]


def _load_cpu_condition_summaries(output_root: Path) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for condition in ("E0", "E2"):
        path = output_root / "eval" / "conditions" / condition / "summary.json"
        payload = _read_json(path)
        if isinstance(payload, dict):
            out[condition] = payload
    return out


def _load_cpu_seed_artifacts(
    output_root: Path,
    seeds: list[int],
    leaf: str,
) -> list[tuple[int, Path, dict[str, Any]]]:
    found: list[tuple[int, Path, dict[str, Any]]] = []
    for seed in seeds:
        path = output_root / leaf.format(seed=seed)
        payload = _read_json(path)
        if isinstance(payload, dict):
            found.append((seed, path, payload))
    return found


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def _cpu_e2_e0_interpretation(stats: dict[str, Any] | None) -> str | None:
    for comp in (stats or {}).get("comparisons") or []:
        if comp.get("high") != "E2" or comp.get("baseline") != "E0":
            continue
        effect = comp.get("effect") or {}
        mean_diff = effect.get("mean_diff")
        threshold_pp = comp.get("threshold_pp")
        supported = bool(effect.get("supported", False))
        if mean_diff is None:
            return (
                "The CPU fallback experiment is evaluated through the paired `E2` vs `E0` "
                "comparison, but no mean difference was available."
            )
        mean_pp = float(mean_diff) * 100.0
        threshold_text = (
            f"the predefined {float(threshold_pp):.1f} percentage point threshold"
            if threshold_pp is not None
            else "the predefined support threshold"
        )
        if supported:
            return (
                f"The CPU fallback experiment supports `E2` over `E0`: mean macro-F1 changes "
                f"by {mean_pp:.1f} percentage points and clears {threshold_text}."
            )
        if mean_pp > 0:
            return (
                f"The CPU fallback experiment gives a partial but inconclusive result. `E2` "
                f"improves over `E0` by {mean_pp:.1f} percentage points in mean macro-F1, but "
                f"the improvement is below {threshold_text}. The paired comparison is therefore "
                "not marked as supported."
            )
        return (
            f"The CPU fallback experiment is inconclusive or negative. `E2` changes mean macro-F1 "
            f"by {mean_pp:.1f} percentage points relative to `E0`, below {threshold_text}. The "
            "paired comparison is therefore not marked as supported."
        )
    return None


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
    cpu_submission = _is_cpu_submission(cfg)
    cpu_seeds = _cpu_seeds(cfg)
    cpu_condition_data = _load_cpu_condition_summaries(output_root) if cpu_submission else {}

    filter_glob = [
        *output_root.glob("filter/seed_*/summary.json"),
        *output_root.glob("filter/seed_*/*/summary.json"),
    ]
    filter_data = _read_json(filter_glob[0]) if filter_glob else None
    filter_path = filter_glob[0] if filter_glob else None
    cpu_filter_data = (
        _load_cpu_seed_artifacts(
            output_root,
            cpu_seeds,
            "filter/seed_{seed}/vae_only/summary.json",
        )
        if cpu_submission
        else []
    )

    quality_metrics = resolve_quality_output_dir(cfg) / "quality_metrics.json"
    quality_data = _read_json(quality_metrics)
    quality_summary = output_root / "quality" / "summary.json"
    quality_summary_data = _read_json(quality_summary)
    quality_report_data = quality_data
    quality_report_path = quality_metrics
    cpu_quality_data = (
        _load_cpu_seed_artifacts(
            output_root,
            cpu_seeds,
            "quality/seed_{seed}/vae_only/quality_metrics.json",
        )
        if cpu_submission
        else []
    )
    if quality_report_data is None and isinstance(quality_summary_data, dict):
        latest_quality = quality_summary_data.get("latest")
        if isinstance(latest_quality, dict):
            quality_report_data = latest_quality
            latest_path = quality_summary_data.get("latest_metrics_path")
            if isinstance(latest_path, str) and latest_path:
                quality_report_path = Path(latest_path)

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

    lcfg_rep = cfg.get("lock") or {}
    l_man = str(lcfg_rep.get("manifest_filename", "run_lock.json")).strip() or "run_lock.json"
    lock_manifest_p = resolve_lock_root(cfg) / l_man
    lock_data = _read_json(lock_manifest_p)

    ecfg_rep = cfg.get("emit") or {}
    e_man = str(ecfg_rep.get("manifest_filename", "run_emit.json")).strip() or "run_emit.json"
    emit_manifest_p = resolve_emit_root(cfg) / e_man
    emit_data = _read_json(emit_manifest_p)

    acfg_rep = cfg.get("ack") or {}
    a_man = str(acfg_rep.get("manifest_filename", "run_ack.json")).strip() or "run_ack.json"
    ack_manifest_p = resolve_ack_root(cfg) / a_man
    ack_data = _read_json(ack_manifest_p)

    ccfg_rep = cfg.get("certify") or {}
    c_man = str(ccfg_rep.get("manifest_filename", "run_certify.json")).strip() or "run_certify.json"
    certify_manifest_p = resolve_certify_root(cfg) / c_man
    certify_data = _read_json(certify_manifest_p)

    rcfg_rep = cfg.get("register") or {}
    r_man = str(rcfg_rep.get("manifest_filename", "run_register.json")).strip() or "run_register.json"
    register_manifest_p = resolve_register_root(cfg) / r_man
    register_data = _read_json(register_manifest_p)
    jl_reg_name = str(rcfg_rep.get("jsonl_filename", "certified_runs.jsonl")).strip() or "certified_runs.jsonl"
    register_jsonl_p = resolve_register_root(cfg) / jl_reg_name

    pcfg_pin = cfg.get("pin") or {}
    pin_man = str(pcfg_pin.get("manifest_filename", "run_pin.json")).strip() or "run_pin.json"
    pin_manifest_p = resolve_pin_root(cfg) / pin_man
    pin_data = _read_json(pin_manifest_p)

    acfg_rep = cfg.get("attest") or {}
    attest_man = str(acfg_rep.get("manifest_filename", "run_attest.json")).strip() or "run_attest.json"
    attest_manifest_p = resolve_attest_root(cfg) / attest_man
    attest_data = _read_json(attest_manifest_p)

    rlcfg_rep = cfg.get("relay") or {}
    relay_man = str(rlcfg_rep.get("manifest_filename", "run_relay.json")).strip() or "run_relay.json"
    relay_manifest_p = resolve_relay_root(cfg) / relay_man
    relay_data = _read_json(relay_manifest_p)

    vcfg_rep = cfg.get("vouch") or {}
    vouch_man = str(vcfg_rep.get("manifest_filename", "run_vouch.json")).strip() or "run_vouch.json"
    vouch_manifest_p = resolve_vouch_root(cfg) / vouch_man
    vouch_data = _read_json(vouch_manifest_p)

    ratify_cfg_rep = cfg.get("ratify") or {}
    ratify_man = str(ratify_cfg_rep.get("manifest_filename", "run_ratify.json")).strip() or "run_ratify.json"
    ratify_manifest_p = resolve_ratify_root(cfg) / ratify_man
    ratify_data = _read_json(ratify_manifest_p)

    enroll_cfg_rep = cfg.get("enroll") or {}
    enroll_man = str(enroll_cfg_rep.get("manifest_filename", "run_enroll.json")).strip() or "run_enroll.json"
    enroll_manifest_p = resolve_enroll_root(cfg) / enroll_man
    enroll_data = _read_json(enroll_manifest_p)
    jl_enroll_name = str(enroll_cfg_rep.get("jsonl_filename", "ratified_tail_runs.jsonl")).strip() or "ratified_tail_runs.jsonl"
    enroll_jsonl_p = resolve_enroll_root(cfg) / jl_enroll_name

    moor_cfg_rep = cfg.get("moor") or {}
    moor_man = str(moor_cfg_rep.get("manifest_filename", "run_moor.json")).strip() or "run_moor.json"
    moor_manifest_p = resolve_moor_root(cfg) / moor_man
    moor_data = _read_json(moor_manifest_p)

    dock_cfg_rep = cfg.get("dock") or {}
    dock_man = str(dock_cfg_rep.get("manifest_filename", "run_dock.json")).strip() or "run_dock.json"
    dock_manifest_p = resolve_dock_root(cfg) / dock_man
    dock_data = _read_json(dock_manifest_p)

    buoy_cfg_rep = cfg.get("buoy") or {}
    buoy_man = str(buoy_cfg_rep.get("manifest_filename", "run_buoy.json")).strip() or "run_buoy.json"
    buoy_manifest_p = resolve_buoy_root(cfg) / buoy_man
    buoy_data = _read_json(buoy_manifest_p)

    cleat_cfg_rep = cfg.get("cleat") or {}
    cleat_man = str(cleat_cfg_rep.get("manifest_filename", "run_cleat.json")).strip() or "run_cleat.json"
    cleat_manifest_p = resolve_cleat_root(cfg) / cleat_man
    cleat_data = _read_json(cleat_manifest_p)

    belay_cfg_rep = cfg.get("belay") or {}
    belay_man = str(belay_cfg_rep.get("manifest_filename", "run_belay.json")).strip() or "run_belay.json"
    belay_manifest_p = resolve_belay_root(cfg) / belay_man
    belay_data = _read_json(belay_manifest_p)

    warp_cfg_rep = cfg.get("warp") or {}
    warp_man = str(warp_cfg_rep.get("manifest_filename", "run_warp.json")).strip() or "run_warp.json"
    warp_manifest_p = resolve_warp_root(cfg) / warp_man
    warp_data = _read_json(warp_manifest_p)
    jl_warp_name = (
        str(warp_cfg_rep.get("jsonl_filename", "belayed_tail_runs.jsonl")).strip() or "belayed_tail_runs.jsonl"
    )
    warp_jsonl_p = resolve_warp_root(cfg) / jl_warp_name

    haul_cfg_rep = cfg.get("haul") or {}
    haul_man = str(haul_cfg_rep.get("manifest_filename", "run_haul.json")).strip() or "run_haul.json"
    haul_manifest_p = resolve_haul_root(cfg) / haul_man
    haul_data = _read_json(haul_manifest_p)

    reeve_cfg_rep = cfg.get("reeve") or {}
    reeve_man = str(reeve_cfg_rep.get("manifest_filename", "run_reeve.json")).strip() or "run_reeve.json"
    reeve_manifest_p = resolve_reeve_root(cfg) / reeve_man
    reeve_data = _read_json(reeve_manifest_p)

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
    if cpu_condition_data:
        for condition in sorted(cpu_condition_data):
            summary = cpu_condition_data[condition]
            agg = summary.get("aggregate", {})
            lines.append(
                f"- **{condition} macro-F1 (mean ± std):** "
                f"{float(agg.get('macro_f1_mean', 0)):.4f} ± "
                f"{float(agg.get('macro_f1_std', 0)):.4f} (n={agg.get('n', 0)})"
            )
            miss = summary.get("seeds_missing") or []
            if miss:
                lines.append(f"- **{condition} missing classify metrics for seeds:** {miss}")
        lines.append("- **Source:** `eval/conditions/{E0,E2}/summary.json`")
    elif eval_data is not None:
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
    if cpu_filter_data:
        pass_rates = [float(payload.get("pass_rate", 0.0)) for _seed, _path, payload in cpu_filter_data]
        lines.append(f"- **Filter summaries loaded:** {len(cpu_filter_data)}/{len(cpu_seeds)}")
        avg = _mean(pass_rates)
        if avg is not None:
            lines.append(f"- **Mean pass rate:** {avg:.4f}")
        for seed, path, payload in cpu_filter_data:
            route = payload.get("filter_route") or payload.get("filter_name") or "—"
            lines.append(
                f"- **Seed {seed}:** pass_rate={float(payload.get('pass_rate', 0)):.4f}, "
                f"route=`{route}`, source=`{_rel(path, output_root)}`"
            )
    elif filter_data is not None and filter_path is not None:
        lines.append(f"- **Pass rate:** {float(filter_data.get('pass_rate', 0)):.4f}")
        lines.append(f"- **Source:** `{_rel(filter_path, output_root)}`")
    else:
        lines.append("_No filter `summary.json` found._")
    lines.extend(["", "## Quality", ""])
    if cpu_quality_data:
        rq3_values = [(payload.get("rq3") or {}).get("supported") for _seed, _path, payload in cpu_quality_data]
        clip_values = [
            float((payload.get("clip") or {}).get("mean"))
            for _seed, _path, payload in cpu_quality_data
            if (payload.get("clip") or {}).get("mean") is not None
        ]
        fid_values = [
            float((payload.get("fid") or {}).get("real_synthetic"))
            for _seed, _path, payload in cpu_quality_data
            if (payload.get("fid") or {}).get("real_synthetic") is not None
        ]
        lines.append(f"- **Quality metrics loaded:** {len(cpu_quality_data)}/{len(cpu_seeds)}")
        lines.append(f"- **RQ3 supported by run:** `{rq3_values}`")
        clip_avg = _mean(clip_values)
        if clip_avg is not None:
            lines.append(f"- **Mean CLIP:** {clip_avg:.4f}")
        fid_avg = _mean(fid_values)
        if fid_avg is not None:
            lines.append(f"- **Mean FID(real, synthetic):** {fid_avg:.4f}")
        lines.append("- **Source:** `quality/seed_<seed>/vae_only/quality_metrics.json`")
    elif quality_report_data is not None:
        rq3 = (quality_report_data.get("rq3") or {}).get("supported")
        clip_mean = (quality_report_data.get("clip") or {}).get("mean")
        fid_rs = (quality_report_data.get("fid") or {}).get("real_synthetic")
        bits = [f"- **RQ3 supported:** `{rq3}`"]
        if clip_mean is not None:
            bits.append(f"- **Mean CLIP:** {float(clip_mean):.4f}")
        if fid_rs is not None:
            bits.append(f"- **FID(real, synthetic):** {float(fid_rs):.4f}")
        bits.append(f"- **Source:** `{_rel(quality_report_path, output_root)}`")
        lines.extend(bits)
    elif quality_summary_data is not None:
        latest = quality_summary_data.get("latest_metrics_path", "—")
        lines.append(f"- **Latest quality summary:** `{latest}`")
    else:
        lines.append("_No quality metrics — run `make quality` after `make filter`._")
    lines.extend(["", "## Paper build", ""])
    if paper_data is not None:
        nart = len(paper_data.get("artifacts", []))
        lines.append(f"- **Manifest:** `{_rel(paper_manifest, paper_root)}` ({nart} artifacts)")
        if not paper_data.get("eval_summary_loaded"):
            if cpu_submission and cpu_condition_data:
                lines.append(
                    "- _CPU condition summaries and `results.csv` were used instead of the legacy aggregate eval summary._"
                )
            else:
                lines.append("- _Eval summary was not present at paper build time._")
    else:
        lines.append("_No `paper/generated/build_manifest.json` — run `make paper`._")
    lines.extend(["", "## Stats rollup", ""])
    if stats_data is not None:
        lines.append(f"- **`stats.json`:** `{_rel(stats_json, output_root)}`")
        ncmp = len(stats_data.get("comparisons") or [])
        lines.append(f"- **Paired comparisons computed:** {ncmp}")
        interpretation = _cpu_e2_e0_interpretation(stats_data) if cpu_submission else None
        if interpretation:
            lines.append(f"- **Interpretation:** {interpretation}")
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
    elif cpu_submission:
        lines.append(
            "_Bundle is produced after the first report pass in `make cpu-submission`; rerun `make report` after `make bundle` to refresh this pointer._"
        )
    else:
        lines.append("_No bundle manifest — run `make bundle` (after figures/stats)._")
    lines.extend(["", "## Verify", ""])
    if verify_data is not None:
        pf = "PASS" if verify_data.get("pass") else "FAIL"
        nf = verify_data.get("n_failed", 0)
        lines.append(f"- **Status:** {pf} ({nf} failed checks)")
        lines.append(f"- **Report:** `{_rel(verify_report, output_root)}`")
    elif cpu_submission:
        lines.append(
            "_Verify is produced after the first report pass in `make cpu-submission`; rerun `make report` after `make verify` to refresh this pointer._"
        )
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
    lines.extend(["", "## Lock", ""])
    if lock_data is not None:
        st = lock_data.get("status", "—")
        lines.append(f"- **Integrity lock:** `{st}` (tail files match ``run_digest.json``)")
        lines.append(f"- **Manifest:** `{_rel(lock_manifest_p, output_root)}`")
    else:
        lines.append("_No lock manifest — run `make lock` after `make digest`._")
    lines.extend(["", "## Emit", ""])
    if emit_data is not None:
        cr = emit_data.get("ci_ready", "—")
        lines.append(f"- **CI manifest:** `ci_ready={cr}` (post-lock summary)")
        lines.append(f"- **Manifest:** `{_rel(emit_manifest_p, output_root)}`")
    else:
        lines.append("_No emit manifest — run `make emit` after `make lock`._")
    lines.extend(["", "## Ack", ""])
    if ack_data is not None:
        st = ack_data.get("status", "—")
        lines.append(f"- **Governance ack:** `{st}` (emit was CI-ready)")
        lines.append(f"- **Manifest:** `{_rel(ack_manifest_p, output_root)}`")
    else:
        lines.append("_No ack manifest — run `make ack` after `make emit`._")
    lines.extend(["", "## Certify", ""])
    if certify_data is not None:
        st = certify_data.get("status", "—")
        lines.append(f"- **Certification:** `{st}` (post-ack stamp)")
        lines.append(f"- **Manifest:** `{_rel(certify_manifest_p, output_root)}`")
    else:
        lines.append("_No certify manifest — run `make certify` after `make ack`._")
    lines.extend(["", "## Register", ""])
    if register_data is not None:
        lines.append(f"- **Certified runs log:** `{_rel(register_jsonl_p, output_root)}` (append-only JSONL)")
        lines.append(f"- **Manifest:** `{_rel(register_manifest_p, output_root)}`")
    else:
        lines.append("_No register manifest — run `make register` after `make certify`._")
    lines.extend(["", "## Pin", ""])
    if pin_data is not None:
        agg = pin_data.get("aggregate_sha256", "—")
        sh = str(agg)[:16] if agg != "—" else "—"
        lines.append(f"- **Aggregate SHA-256 (register artifacts):** `{sh}…`")
        lines.append(f"- **Manifest:** `{_rel(pin_manifest_p, output_root)}`")
    else:
        lines.append("_No pin manifest — run `make pin` after `make register`._")
    lines.extend(["", "## Attest", ""])
    if attest_data is not None:
        st = attest_data.get("status", "—")
        lines.append(f"- **Pin re-check:** `{st}` (register files match ``run_pin.json``)")
        lines.append(f"- **Manifest:** `{_rel(attest_manifest_p, output_root)}`")
    else:
        lines.append("_No attest manifest — run `make attest` after `make pin`._")
    lines.extend(["", "## Relay", ""])
    if relay_data is not None:
        rcr = relay_data.get("register_ci_ready")
        rcr_s = "true" if rcr is True else ("false" if rcr is False else "—")
        lines.append(f"- **Register-tail CI:** `register_ci_ready={rcr_s}` (post-attest summary)")
        lines.append(f"- **Manifest:** `{_rel(relay_manifest_p, output_root)}`")
    else:
        lines.append("_No relay manifest — run `make relay` after `make attest`._")
    lines.extend(["", "## Vouch", ""])
    if vouch_data is not None:
        st = vouch_data.get("status", "—")
        lines.append(f"- **Register-tail ack:** `{st}` (post-relay stamp)")
        lines.append(f"- **Manifest:** `{_rel(vouch_manifest_p, output_root)}`")
    else:
        lines.append("_No vouch manifest — run `make vouch` after `make relay`._")
    lines.extend(["", "## Ratify", ""])
    if ratify_data is not None:
        st = ratify_data.get("status", "—")
        lines.append(f"- **Register-tail certification:** `{st}` (post-vouch stamp)")
        lines.append(f"- **Manifest:** `{_rel(ratify_manifest_p, output_root)}`")
    else:
        lines.append("_No ratify manifest — run `make ratify` after `make vouch`._")
    lines.extend(["", "## Enroll", ""])
    if enroll_data is not None:
        lines.append(f"- **Ratified-tail log:** `{_rel(enroll_jsonl_p, output_root)}` (append-only JSONL)")
        lines.append(f"- **Manifest:** `{_rel(enroll_manifest_p, output_root)}`")
    else:
        lines.append("_No enroll manifest — run `make enroll` after `make ratify`._")
    lines.extend(["", "## Moor", ""])
    if moor_data is not None:
        agg = moor_data.get("aggregate_sha256", "—")
        sh = str(agg)[:16] if agg != "—" else "—"
        lines.append(f"- **Aggregate SHA-256 (enroll artifacts):** `{sh}…`")
        lines.append(f"- **Manifest:** `{_rel(moor_manifest_p, output_root)}`")
    else:
        lines.append("_No moor manifest — run `make moor` after `make enroll`._")
    lines.extend(["", "## Dock", ""])
    if dock_data is not None:
        st = dock_data.get("status", "—")
        lines.append(f"- **Enroll re-check:** `{st}` (enroll files match ``run_moor.json``)")
        lines.append(f"- **Manifest:** `{_rel(dock_manifest_p, output_root)}`")
    else:
        lines.append("_No dock manifest — run `make dock` after `make moor`._")
    lines.extend(["", "## Buoy", ""])
    if buoy_data is not None:
        etcr = buoy_data.get("enroll_tail_ci_ready")
        etcr_s = "true" if etcr is True else ("false" if etcr is False else "—")
        lines.append(f"- **Enroll-tail CI:** `enroll_tail_ci_ready={etcr_s}` (post-dock summary)")
        lines.append(f"- **Manifest:** `{_rel(buoy_manifest_p, output_root)}`")
    else:
        lines.append("_No buoy manifest — run `make buoy` after `make dock`._")
    lines.extend(["", "## Cleat", ""])
    if cleat_data is not None:
        st = cleat_data.get("status", "—")
        lines.append(f"- **Status:** `{st}` (post-buoy governance stamp)")
        lines.append(f"- **Manifest:** `{_rel(cleat_manifest_p, output_root)}`")
    else:
        lines.append("_No cleat manifest — run `make cleat` after `make buoy`._")
    lines.extend(["", "## Belay", ""])
    if belay_data is not None:
        st = belay_data.get("status", "—")
        lines.append(f"- **Status:** `{st}` (enroll-tail ratification after cleat)")
        lines.append(f"- **Manifest:** `{_rel(belay_manifest_p, output_root)}`")
    else:
        lines.append("_No belay manifest — run `make belay` after `make cleat`._")
    lines.extend(["", "## Warp", ""])
    if warp_data is not None:
        lines.append(f"- **Belayed-tail log:** `{_rel(warp_jsonl_p, output_root)}` (append-only JSONL)")
        lines.append(f"- **Manifest:** `{_rel(warp_manifest_p, output_root)}`")
    else:
        lines.append("_No warp manifest — run `make warp` after `make belay`._")
    lines.extend(["", "## Haul", ""])
    if haul_data is not None:
        agg = haul_data.get("aggregate_sha256", "—")
        sh = str(agg)[:16] if agg != "—" else "—"
        lines.append(f"- **Aggregate SHA-256 (warp artifacts):** `{sh}…`")
        lines.append(f"- **Manifest:** `{_rel(haul_manifest_p, output_root)}`")
    else:
        lines.append("_No haul manifest — run `make haul` after `make warp`._")
    lines.extend(["", "## Reeve", ""])
    if reeve_data is not None:
        st = reeve_data.get("status", "—")
        lines.append(f"- **Warp re-check:** `{st}` (warp files match ``run_haul.json``)")
        lines.append(f"- **Manifest:** `{_rel(reeve_manifest_p, output_root)}`")
    else:
        lines.append("_No reeve manifest — run `make reeve` after `make haul`._")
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
        "cpu_submission": cpu_submission,
        "eval_summary_path": str(eval_path) if eval_data is not None else None,
        "condition_summary_paths": {
            condition: str(output_root / "eval" / "conditions" / condition / "summary.json")
            for condition in sorted(cpu_condition_data)
        },
        "filter_summary_path": str(filter_path) if filter_path is not None else None,
        "filter_summary_paths": [str(path) for _seed, path, _payload in cpu_filter_data],
        "paper_manifest_path": str(paper_manifest) if paper_data is not None else None,
        "run_manifest_path": str(run_manifest) if run_data is not None else None,
        "eval_summary_loaded": eval_data is not None or bool(cpu_condition_data),
        "quality_metrics_path": str(quality_report_path) if quality_report_data is not None else None,
        "quality_metrics_paths": [str(path) for _seed, path, _payload in cpu_quality_data],
        "quality_summary_path": str(quality_summary) if quality_summary_data is not None else None,
        "rq3_supported": (
            [(payload.get("rq3") or {}).get("supported") for _seed, _path, payload in cpu_quality_data]
            if cpu_quality_data
            else (
                (quality_report_data.get("rq3") or {}).get("supported")
                if isinstance(quality_report_data, dict)
                else None
            )
        ),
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
        "lock_manifest_path": str(lock_manifest_p) if lock_data is not None else None,
        "emit_manifest_path": str(emit_manifest_p) if emit_data is not None else None,
        "ack_manifest_path": str(ack_manifest_p) if ack_data is not None else None,
        "certify_manifest_path": str(certify_manifest_p) if certify_data is not None else None,
        "register_manifest_path": str(register_manifest_p) if register_data is not None else None,
        "register_jsonl_path": str(register_jsonl_p) if register_data is not None else None,
        "pin_manifest_path": str(pin_manifest_p) if pin_data is not None else None,
        "pin_aggregate_sha256": pin_data.get("aggregate_sha256") if isinstance(pin_data, dict) else None,
        "attest_manifest_path": str(attest_manifest_p) if attest_data is not None else None,
        "attest_status": attest_data.get("status") if isinstance(attest_data, dict) else None,
        "relay_manifest_path": str(relay_manifest_p) if relay_data is not None else None,
        "register_ci_ready": relay_data.get("register_ci_ready")
        if isinstance(relay_data, dict)
        else None,
        "vouch_manifest_path": str(vouch_manifest_p) if vouch_data is not None else None,
        "vouch_status": vouch_data.get("status") if isinstance(vouch_data, dict) else None,
        "ratify_manifest_path": str(ratify_manifest_p) if ratify_data is not None else None,
        "ratify_status": ratify_data.get("status") if isinstance(ratify_data, dict) else None,
        "enroll_manifest_path": str(enroll_manifest_p) if enroll_data is not None else None,
        "enroll_jsonl_path": str(enroll_jsonl_p) if enroll_data is not None else None,
        "moor_manifest_path": str(moor_manifest_p) if moor_data is not None else None,
        "moor_aggregate_sha256": moor_data.get("aggregate_sha256") if isinstance(moor_data, dict) else None,
        "dock_manifest_path": str(dock_manifest_p) if dock_data is not None else None,
        "dock_status": dock_data.get("status") if isinstance(dock_data, dict) else None,
        "buoy_manifest_path": str(buoy_manifest_p) if buoy_data is not None else None,
        "enroll_tail_ci_ready": buoy_data.get("enroll_tail_ci_ready")
        if isinstance(buoy_data, dict)
        else None,
        "cleat_manifest_path": str(cleat_manifest_p) if cleat_data is not None else None,
        "cleat_status": cleat_data.get("status") if isinstance(cleat_data, dict) else None,
        "cleat_enroll_tail_ci_ready": cleat_data.get("enroll_tail_ci_ready")
        if isinstance(cleat_data, dict)
        else None,
        "belay_manifest_path": str(belay_manifest_p) if belay_data is not None else None,
        "belay_status": belay_data.get("status") if isinstance(belay_data, dict) else None,
        "belay_enroll_tail_ci_ready": belay_data.get("enroll_tail_ci_ready")
        if isinstance(belay_data, dict)
        else None,
        "warp_manifest_path": str(warp_manifest_p) if warp_data is not None else None,
        "warp_jsonl_path": str(warp_jsonl_p) if warp_data is not None else None,
        "haul_manifest_path": str(haul_manifest_p) if haul_data is not None else None,
        "haul_aggregate_sha256": haul_data.get("aggregate_sha256") if isinstance(haul_data, dict) else None,
        "reeve_manifest_path": str(reeve_manifest_p) if reeve_data is not None else None,
        "reeve_status": reeve_data.get("status") if isinstance(reeve_data, dict) else None,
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
