"""Run multiple orchestration stages in sequence (full Tier-0 workflow)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from defectslerp.orchestration.ack_stage import run_ack_stage
from defectslerp.orchestration.archive_stage import run_archive_stage
from defectslerp.orchestration.attest_stage import run_attest_stage
from defectslerp.orchestration.belay_stage import run_belay_stage
from defectslerp.orchestration.bundle_stage import run_bundle_stage
from defectslerp.orchestration.buoy_stage import run_buoy_stage
from defectslerp.orchestration.certify_stage import run_certify_stage
from defectslerp.orchestration.classify_stage import run_classify_stage
from defectslerp.orchestration.cleat_stage import run_cleat_stage
from defectslerp.orchestration.closeout_stage import run_closeout_stage
from defectslerp.orchestration.complete_stage import run_complete_stage
from defectslerp.orchestration.data_stage import run_data_stage
from defectslerp.orchestration.digest_stage import run_digest_stage
from defectslerp.orchestration.dock_stage import run_dock_stage
from defectslerp.orchestration.emit_stage import run_emit_stage
from defectslerp.orchestration.enroll_stage import run_enroll_stage
from defectslerp.orchestration.evaluate_stage import run_evaluate_stage
from defectslerp.orchestration.export_stage import run_export_stage
from defectslerp.orchestration.figures_stage import run_figures_stage
from defectslerp.orchestration.filter_stage import run_filter_stage
from defectslerp.orchestration.finish_stage import run_finish_stage
from defectslerp.orchestration.gate_stage import run_gate_stage
from defectslerp.orchestration.generate_stage import run_generate_stage
from defectslerp.orchestration.handoff_stage import run_handoff_stage
from defectslerp.orchestration.haul_stage import run_haul_stage
from defectslerp.orchestration.index_stage import run_index_stage
from defectslerp.orchestration.ledger_stage import run_ledger_stage
from defectslerp.orchestration.lock_stage import run_lock_stage
from defectslerp.orchestration.lora_stage import run_lora_stage
from defectslerp.orchestration.moor_stage import run_moor_stage
from defectslerp.orchestration.pack_stage import run_pack_stage
from defectslerp.orchestration.paper_stage import run_paper_stage
from defectslerp.orchestration.pin_stage import run_pin_stage
from defectslerp.orchestration.provenance_stage import run_provenance_stage
from defectslerp.orchestration.publish_stage import run_publish_stage
from defectslerp.orchestration.quality_stage import run_quality_stage
from defectslerp.orchestration.ratify_stage import run_ratify_stage
from defectslerp.orchestration.receipt_stage import run_receipt_stage
from defectslerp.orchestration.reeve_stage import run_reeve_stage
from defectslerp.orchestration.register_stage import run_register_stage
from defectslerp.orchestration.relay_stage import run_relay_stage
from defectslerp.orchestration.release_stage import run_release_stage
from defectslerp.orchestration.report_stage import run_report_stage
from defectslerp.orchestration.seal_stage import run_seal_stage
from defectslerp.orchestration.snapshot_stage import run_snapshot_stage
from defectslerp.orchestration.stats_stage import run_stats_stage
from defectslerp.orchestration.tier0_stage import run_tier0_stage
from defectslerp.orchestration.verify_stage import run_verify_stage
from defectslerp.orchestration.vouch_stage import run_vouch_stage
from defectslerp.orchestration.warp_stage import run_warp_stage
from defectslerp.orchestration.witness_stage import run_witness_stage

DEFAULT_STAGE_ORDER = (
    "data",
    "lora",
    "generate",
    "filter",
    "quality",
    "classify",
    "evaluate",
    "tier0",
    "paper",
    "report",
    "stats",
    "figures",
    "bundle",
    "verify",
    "archive",
    "release",
    "ledger",
    "complete",
    "provenance",
    "export",
    "seal",
    "gate",
    "receipt",
    "publish",
    "closeout",
    "snapshot",
    "pack",
    "handoff",
    "witness",
    "finish",
    "index",
    "digest",
    "lock",
    "emit",
    "ack",
    "certify",
    "register",
    "pin",
    "attest",
    "relay",
    "vouch",
    "ratify",
    "enroll",
    "moor",
    "dock",
    "buoy",
    "cleat",
    "belay",
    "warp",
    "haul",
    "reeve",
)


class PipelineError(RuntimeError):
    """Raised when a stage inside ``run_pipeline_stage`` fails."""

    def __init__(self, stage: str, original: Exception) -> None:
        super().__init__(f"Pipeline failed at stage '{stage}': {original}")
        self.stage = stage
        self.original = original


def _handlers() -> dict[str, Callable[..., Any]]:
    return {
        "data": run_data_stage,
        "lora": run_lora_stage,
        "generate": run_generate_stage,
        "filter": run_filter_stage,
        "quality": run_quality_stage,
        "classify": run_classify_stage,
        "evaluate": run_evaluate_stage,
        "tier0": run_tier0_stage,
        "paper": run_paper_stage,
        "report": run_report_stage,
        "stats": run_stats_stage,
        "figures": run_figures_stage,
        "bundle": run_bundle_stage,
        "verify": run_verify_stage,
        "archive": run_archive_stage,
        "release": run_release_stage,
        "ledger": run_ledger_stage,
        "complete": run_complete_stage,
        "provenance": run_provenance_stage,
        "export": run_export_stage,
        "seal": run_seal_stage,
        "gate": run_gate_stage,
        "receipt": run_receipt_stage,
        "publish": run_publish_stage,
        "closeout": run_closeout_stage,
        "snapshot": run_snapshot_stage,
        "pack": run_pack_stage,
        "handoff": run_handoff_stage,
        "witness": run_witness_stage,
        "finish": run_finish_stage,
        "index": run_index_stage,
        "digest": run_digest_stage,
        "lock": run_lock_stage,
        "emit": run_emit_stage,
        "ack": run_ack_stage,
        "certify": run_certify_stage,
        "register": run_register_stage,
        "pin": run_pin_stage,
        "attest": run_attest_stage,
        "relay": run_relay_stage,
        "vouch": run_vouch_stage,
        "ratify": run_ratify_stage,
        "enroll": run_enroll_stage,
        "moor": run_moor_stage,
        "dock": run_dock_stage,
        "buoy": run_buoy_stage,
        "cleat": run_cleat_stage,
        "belay": run_belay_stage,
        "warp": run_warp_stage,
        "haul": run_haul_stage,
        "reeve": run_reeve_stage,
    }


def run_pipeline_stage(cfg: dict[str, Any]) -> dict[str, Any]:
    """Execute stages in order; skipped stages are recorded but not run."""
    pipeline_cfg = cfg.get("pipeline", {})
    handlers = _handlers()

    raw_order = pipeline_cfg.get("stages")
    if raw_order:
        order = tuple(str(s) for s in raw_order)
    else:
        order = DEFAULT_STAGE_ORDER

    unknown = [s for s in order if s not in handlers]
    if unknown:
        raise ValueError(f"Unknown pipeline stage(s): {unknown}. Valid: {sorted(handlers)}")

    skip = {str(s) for s in pipeline_cfg.get("skip", [])}

    if pipeline_cfg.get("dry_run", False):
        planned = [s for s in order if s not in skip]
        return {
            "dry_run": True,
            "stages_planned": planned,
            "stages_skipped_config": sorted(skip),
        }

    results: dict[str, Any] = {}
    for name in order:
        if name in skip:
            results[name] = {"skipped": True, "reason": "listed in pipeline.skip"}
            continue
        try:
            results[name] = handlers[name](cfg)
        except Exception as exc:
            raise PipelineError(name, exc) from exc

    return {
        "dry_run": False,
        "stages_run": [k for k, v in results.items() if not (isinstance(v, dict) and v.get("skipped"))],
        "results": results,
    }
