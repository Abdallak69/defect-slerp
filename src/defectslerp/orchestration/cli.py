"""Command-line orchestration entrypoint."""

from __future__ import annotations

import argparse
from pathlib import Path

from defectslerp.augmentation.filters import MissingFilterDependencyError
from defectslerp.diffusion.lora import MissingDiffusionDependencyError
from defectslerp.orchestration.archive_stage import run_archive_stage
from defectslerp.orchestration.bundle_stage import run_bundle_stage
from defectslerp.orchestration.classify_stage import run_classify_stage
from defectslerp.orchestration.closeout_stage import run_closeout_stage
from defectslerp.orchestration.complete_stage import run_complete_stage
from defectslerp.orchestration.config import load_config, set_all_seeds
from defectslerp.orchestration.data_stage import run_data_stage
from defectslerp.orchestration.digest_stage import run_digest_stage
from defectslerp.orchestration.evaluate_stage import run_evaluate_stage
from defectslerp.orchestration.export_stage import run_export_stage
from defectslerp.orchestration.figures_stage import run_figures_stage
from defectslerp.orchestration.filter_stage import (
    dependency_error_message as filter_dependency_error_message,
)
from defectslerp.orchestration.filter_stage import (
    run_filter_stage,
)
from defectslerp.orchestration.finish_stage import run_finish_stage
from defectslerp.orchestration.gate_stage import run_gate_stage
from defectslerp.orchestration.generate_stage import (
    dependency_error_message as generate_dependency_error_message,
)
from defectslerp.orchestration.generate_stage import (
    run_generate_stage,
)
from defectslerp.orchestration.handoff_stage import run_handoff_stage
from defectslerp.orchestration.index_stage import run_index_stage
from defectslerp.orchestration.ledger_stage import run_ledger_stage
from defectslerp.orchestration.lora_stage import (
    ModelAccessError,
    dependency_error_message,
    run_lora_stage,
)
from defectslerp.orchestration.manifest import write_manifest
from defectslerp.orchestration.pack_stage import run_pack_stage
from defectslerp.orchestration.paper_stage import run_paper_stage
from defectslerp.orchestration.pipeline_stage import PipelineError, run_pipeline_stage
from defectslerp.orchestration.provenance_stage import run_provenance_stage
from defectslerp.orchestration.publish_stage import run_publish_stage
from defectslerp.orchestration.receipt_stage import run_receipt_stage
from defectslerp.orchestration.release_stage import run_release_stage
from defectslerp.orchestration.report_stage import run_report_stage
from defectslerp.orchestration.seal_stage import run_seal_stage
from defectslerp.orchestration.snapshot_stage import run_snapshot_stage
from defectslerp.orchestration.stats_stage import run_stats_stage
from defectslerp.orchestration.verify_stage import run_verify_stage
from defectslerp.orchestration.witness_stage import run_witness_stage

STAGES = (
    "data",
    "lora",
    "generate",
    "filter",
    "classify",
    "evaluate",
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
    "pipeline",
    "smoke",
)


def run_stage(stage: str, config_path: Path) -> None:
    """Dispatch one pipeline stage.

    The stage implementations are intentionally stubbed so each module can be
    filled in without changing the external workflow.
    """
    cfg = load_config(config_path)
    set_all_seeds(int(cfg.get("seed", 42)))
    output_root = Path(cfg.get("paths", {}).get("output_root", "outputs"))
    write_manifest(output_root / "manifest.json", cfg)

    if stage == "smoke":
        print(f"Loaded config from {config_path}")
        print(f"Configured stage list: {', '.join(STAGES)}")
        print(f"Wrote manifest to {output_root / 'manifest.json'}")
        return

    if stage == "data":
        written = run_data_stage(cfg)
        print("Data stage complete. Wrote split files:")
        for path in written:
            print(f"- {path}")
        return

    if stage == "lora":
        try:
            result = run_lora_stage(cfg)
        except RuntimeError as exc:
            message = dependency_error_message(exc) if exc.__class__.__name__ == "MissingDiffusionDependencyError" else str(exc)
            raise SystemExit(message) from exc
        print("LoRA stage complete.")
        print(f"- Seed: {result['seed']}")
        print(f"- Real defect items: {result['num_items']}")
        print(f"- Steps: {result['steps']}")
        print(f"- Checkpoint: {result['checkpoint_dir']}")
        if result["losses"]:
            print(f"- Final loss: {result['losses'][-1]:.6f}")
        return

    if stage == "generate":
        try:
            result = run_generate_stage(cfg)
        except MissingDiffusionDependencyError as exc:
            raise SystemExit(generate_dependency_error_message(exc)) from exc
        except ModelAccessError as exc:
            raise SystemExit(str(exc)) from exc
        print("Generate stage complete.")
        print(f"- Seed: {result['seed']}")
        print(f"- Mode: {result['mode']}")
        print(f"- Pairs: {result['pairs']}")
        print(f"- Output: {result['out_dir']}")
        if result.get("dry_run"):
            print("- (dry run; no images written)")
        return

    if stage == "filter":
        try:
            result = run_filter_stage(cfg)
        except MissingFilterDependencyError as exc:
            raise SystemExit(filter_dependency_error_message(exc)) from exc
        except FileNotFoundError as exc:
            raise SystemExit(str(exc)) from exc
        print("Filter stage complete.")
        print(f"- Seed: {result['seed']}")
        scanned = result.get("images", result.get("images_found", 0))
        print(f"- Images scanned: {scanned}")
        print(f"- Passed: {result.get('pass_count', '—')}")
        print(f"- Pass rate: {result.get('pass_rate', '—')}")
        print(f"- Output: {result['out_dir']}")
        if result.get("dry_run"):
            print("- (dry run)")
        elif result.get("fallback_note"):
            print(f"- Note: {result['fallback_note']}")
        return

    if stage == "classify":
        try:
            result = run_classify_stage(cfg)
        except FileNotFoundError as exc:
            raise SystemExit(str(exc)) from exc
        except ValueError as exc:
            raise SystemExit(str(exc)) from exc
        print("Classify stage complete.")
        print(f"- Seed: {result['seed']}")
        if result.get("dry_run"):
            print(f"- Train/val/test counts: {result['train_n']}/{result['val_n']}/{result['test_n']}")
            print("- (dry run; no training)")
        else:
            print(f"- Epochs run: {result['epochs_trained']}")
            print(f"- Best val macro-F1: {result['best_val_macro_f1']:.4f}")
            print(f"- Test accuracy: {result['test_accuracy']:.4f}")
            print(f"- Test macro-F1: {result['test_macro_f1']:.4f}")
            print(f"- Checkpoint: {result['checkpoint']}")
        return

    if stage == "evaluate":
        try:
            result = run_evaluate_stage(cfg)
        except FileNotFoundError as exc:
            raise SystemExit(str(exc)) from exc
        print("Evaluate stage complete.")
        if result.get("dry_run"):
            print(f"- Seeds (planned): {result['seeds_requested']}")
            print("- (dry run; summary.json not written)")
        else:
            print(f"- Seeds aggregated: {result['n_seeds']}")
            print(f"- Macro-F1 mean ± std: {result['macro_f1_mean']:.4f} ± {result['macro_f1_std']:.4f}")
            if result.get("missing_seeds"):
                print(f"- Warning: missing classify outputs for seeds {result['missing_seeds']}")
            print(f"- Summary: {result['summary_path']}")
        return

    if stage == "paper":
        result = run_paper_stage(cfg)
        print("Paper stage complete.")
        print(f"- Paper root: {result['paper_root']}")
        if result.get("dry_run"):
            print(f"- Eval summary path: {result['eval_summary_path']}")
            print("- (dry run; no files written)")
        else:
            print(f"- Eval summary used: {result['eval_summary_used']}")
            print(f"- Manifest: {result['manifest_path']}")
            if result.get("figure_note"):
                print(f"- Figure: skipped ({result['figure_note']})")
        return

    if stage == "report":
        result = run_report_stage(cfg)
        print("Report stage complete.")
        if result.get("dry_run"):
            print(f"- Output dir (planned): {result['out_dir']}")
            print("- (dry run; no files written)")
        else:
            print(f"- Directory: {result['out_dir']}")
            print(f"- Index: {result['index_path']}")
            print(f"- Summary: {result['summary_path']}")
        return

    if stage == "stats":
        try:
            result = run_stats_stage(cfg)
        except FileNotFoundError as exc:
            raise SystemExit(str(exc)) from exc
        print("Stats stage complete.")
        if result.get("dry_run"):
            print(f"- results.csv (planned): {result['results_csv']}")
            print(f"- stats.json (planned): {result['stats_json']}")
            print("- (dry run; no files written)")
        else:
            print(f"- CSV rows: {result['n_csv_rows']}")
            print(f"- Paired comparisons: {result['n_comparisons']}")
            print(f"- results.csv: {result['results_csv']}")
            print(f"- stats.json: {result['stats_json']}")
        return

    if stage == "figures":
        try:
            result = run_figures_stage(cfg)
        except FileNotFoundError as exc:
            raise SystemExit(str(exc)) from exc
        except (RuntimeError, ValueError) as exc:
            raise SystemExit(str(exc)) from exc
        print("Figures stage complete.")
        if result.get("dry_run"):
            print(f"- Chart (planned): {result['macro_f1_chart']}")
            print("- (dry run; no files written)")
        else:
            print(f"- Macro-F1 chart: {result['macro_f1_chart']}")
            print(f"- Manifest: {result['manifest_path']}")
            print(f"- Conditions: {', '.join(result['conditions_plotted'])}")
        return

    if stage == "bundle":
        try:
            result = run_bundle_stage(cfg)
        except FileNotFoundError as exc:
            raise SystemExit(str(exc)) from exc
        print("Bundle stage complete.")
        if result.get("dry_run"):
            print(f"- Bundle dir (planned): {result['bundle_root']}")
            print("- (dry run; no files written)")
        else:
            print(f"- Manifest: {result['manifest_path']}")
            print(f"- Artifacts present: {result['n_present']}/{result['n_total']}")
            if result.get("missing_required"):
                print(f"- Missing required: {result['missing_required']}")
            if result.get("copy"):
                print("- Copied files under bundle/mirror/")
        return

    if stage == "verify":
        try:
            result = run_verify_stage(cfg)
        except RuntimeError as exc:
            raise SystemExit(str(exc)) from exc
        print("Verify stage complete.")
        if result.get("dry_run"):
            print(f"- Report (planned): {result['report_path']}")
            print("- (dry run; no files written)")
        else:
            status = "PASS" if result["pass"] else "FAIL"
            print(f"- Status: {status} ({result['n_failed']} failed checks of {result['n_checks']})")
            print(f"- Report: {result['report_path']}")
        return

    if stage == "archive":
        try:
            result = run_archive_stage(cfg)
        except FileNotFoundError as exc:
            raise SystemExit(str(exc)) from exc
        except RuntimeError as exc:
            raise SystemExit(str(exc)) from exc
        print("Archive stage complete.")
        if result.get("dry_run"):
            print(f"- Zip (planned): {result['zip_path_planned']}")
            print("- (dry run; no files written)")
        else:
            print(f"- Zip: {result['zip_path']}")
            print(f"- Files packed: {result['n_files']}")
            print(f"- Manifest: {result['manifest_path']}")
        return

    if stage == "release":
        try:
            result = run_release_stage(cfg)
        except FileNotFoundError as exc:
            raise SystemExit(str(exc)) from exc
        except ValueError as exc:
            raise SystemExit(str(exc)) from exc
        print("Release stage complete.")
        if result.get("dry_run"):
            print(f"- Release dir (planned): {result['release_root']}")
            print("- (dry run; no files written)")
        else:
            print(f"- SHA-256: {result['sha256']}")
            print(f"- Manifest: {result['manifest_path']}")
            print(f"- Checksum file: {result['checksum_path']}")
            if result.get("git_revision"):
                print(f"- Git: {result['git_revision']}")
        return

    if stage == "ledger":
        try:
            result = run_ledger_stage(cfg)
        except FileNotFoundError as exc:
            raise SystemExit(str(exc)) from exc
        print("Ledger stage complete.")
        if result.get("dry_run"):
            print(f"- Ledger file (planned): {result['ledger_path']}")
            print("- (dry run; no append)")
        else:
            print(f"- Appended to: {result['ledger_path']}")
            print(f"- Fields: {', '.join(result['record_keys'])}")
        return

    if stage == "complete":
        result = run_complete_stage(cfg)
        print("Complete stage finished.")
        if result.get("dry_run"):
            print(f"- Stamp (planned): {result['stamp_path']}")
            print("- (dry run; no file written)")
        else:
            print(f"- Stamp: {result['stamp_path']}")
            print(f"- Artifacts present: {result['n_artifacts_present']}/11")
            if result.get("verify_pass") is not None:
                print(f"- Verify pass: {result['verify_pass']}")
            print(f"- Ledger rows: {result['ledger_rows']}")
        return

    if stage == "provenance":
        result = run_provenance_stage(cfg)
        print("Provenance stage complete.")
        if result.get("dry_run"):
            print(f"- Manifest (planned): {result['manifest_path']}")
            print("- (dry run; no file written)")
        else:
            print(f"- Manifest: {result['manifest_path']}")
            print(f"- pip freeze lines recorded: {result['pip_freeze_lines']}")
        return

    if stage == "export":
        try:
            result = run_export_stage(cfg)
        except FileNotFoundError as exc:
            raise SystemExit(str(exc)) from exc
        except ValueError as exc:
            raise SystemExit(str(exc)) from exc
        print("Export stage complete.")
        if result.get("dry_run"):
            print(f"- Dest (planned): {result['dest_dir']}")
            print(f"- Files (planned): {result['planned_n_files']}")
            print("- (dry run; no copies)")
        else:
            print(f"- Dest: {result['dest_dir']}")
            print(f"- Copied: {result['n_copied']} file(s)")
            print(f"- Manifest: {result['manifest_path']}")
        return

    if stage == "seal":
        try:
            result = run_seal_stage(cfg)
        except FileNotFoundError as exc:
            raise SystemExit(str(exc)) from exc
        print("Seal stage complete.")
        if result.get("dry_run"):
            print(f"- Export dir (planned): {result['export_dest']}")
            print(f"- Seal manifest (planned): {result['seal_path']}")
            print("- (dry run; no file written)")
        else:
            print(f"- Export dir: {result['export_dest']}")
            print(f"- Files sealed: {result['n_files']}")
            print(f"- Bundle SHA-256: {result['bundle_sha256']}")
            print(f"- Manifest: {result['seal_path']}")
        return

    if stage == "gate":
        try:
            result = run_gate_stage(cfg)
        except RuntimeError as exc:
            raise SystemExit(str(exc)) from exc
        print("Gate stage complete.")
        if result.get("dry_run"):
            print(f"- Report (planned): {result['gate_path']}")
            print("- (dry run; no file written)")
        else:
            status = "PASS" if result["pass"] else "FAIL"
            print(f"- Status: {status} ({result['n_failed']} failed of {result['n_checks']} checks)")
            print(f"- Report: {result['gate_path']}")
        return

    if stage == "receipt":
        try:
            result = run_receipt_stage(cfg)
        except FileNotFoundError as exc:
            raise SystemExit(str(exc)) from exc
        except RuntimeError as exc:
            raise SystemExit(str(exc)) from exc
        print("Receipt stage complete.")
        if result.get("dry_run"):
            print(f"- Receipt file (planned): {result['receipt_path']}")
            print("- (dry run; no append)")
        else:
            print(f"- Appended to: {result['receipt_path']}")
            print(f"- Fields: {', '.join(result['record_keys'])}")
        return

    if stage == "publish":
        try:
            result = run_publish_stage(cfg)
        except RuntimeError as exc:
            raise SystemExit(str(exc)) from exc
        print("Publish stage complete.")
        if result.get("dry_run"):
            print(f"- Manifest (planned): {result['manifest_path']}")
            print("- (dry run; no file written)")
        else:
            print(f"- Artifacts present: {result['n_present']}/{result['n_total']}")
            print(f"- Manifest: {result['manifest_path']}")
        return

    if stage == "closeout":
        try:
            result = run_closeout_stage(cfg)
        except FileNotFoundError as exc:
            raise SystemExit(str(exc)) from exc
        except RuntimeError as exc:
            raise SystemExit(str(exc)) from exc
        print("Closeout stage complete.")
        if result.get("dry_run"):
            print(f"- Manifest (planned): {result['manifest_path']}")
            print("- (dry run; no file written)")
        else:
            cc = result.get("catalog_complete")
            extra = f", catalog_complete={cc}" if cc is not None else ""
            print(f"- Manifest: {result['manifest_path']}{extra}")
        return

    if stage == "snapshot":
        try:
            result = run_snapshot_stage(cfg)
        except FileNotFoundError as exc:
            raise SystemExit(str(exc)) from exc
        except ValueError as exc:
            raise SystemExit(str(exc)) from exc
        print("Snapshot stage complete.")
        if result.get("dry_run"):
            print(f"- Dest (planned): {result['dest_dir']}")
            print(f"- Files (planned): {result['planned_n_files']}")
            print("- (dry run; no copies)")
        else:
            print(f"- Dest: {result['dest_dir']}")
            print(f"- Copied: {result['n_copied']} file(s)")
            print(f"- Manifest: {result['manifest_path']}")
        return

    if stage == "pack":
        try:
            result = run_pack_stage(cfg)
        except FileNotFoundError as exc:
            raise SystemExit(str(exc)) from exc
        except ValueError as exc:
            raise SystemExit(str(exc)) from exc
        except FileExistsError as exc:
            raise SystemExit(str(exc)) from exc
        print("Pack stage complete.")
        if result.get("dry_run"):
            print(f"- Source (planned): {result['source_dir']}")
            print(f"- Zip (planned): {result['zip_path_planned']}")
            print("- (dry run; no zip written)")
        else:
            print(f"- Source: {result['source_dir']}")
            print(f"- Zip: {result['zip_path']}")
            print(f"- SHA-256: {result['sha256']}")
            print(f"- Members: {result['n_zip_members']}")
            print(f"- Manifest: {result['manifest_path']}")
        return

    if stage == "handoff":
        try:
            result = run_handoff_stage(cfg)
        except FileNotFoundError as exc:
            raise SystemExit(str(exc)) from exc
        except ValueError as exc:
            raise SystemExit(str(exc)) from exc
        print("Handoff stage complete.")
        if result.get("dry_run"):
            print(f"- Dest (planned): {result['dest_dir']}")
            print(f"- Pack manifest: {result['pack_manifest_path']}")
            print(f"- Zip (from manifest): {result['zip_path_planned']}")
            print("- (dry run; no copies)")
        else:
            print(f"- Dest: {result['dest_dir']}")
            print(f"- Copied: {result['n_copied']} file(s)")
            print(f"- Zip: {result['zip_dest']}")
            print(f"- Manifest: {result['manifest_path']}")
        return

    if stage == "witness":
        try:
            result = run_witness_stage(cfg)
        except FileNotFoundError as exc:
            raise SystemExit(str(exc)) from exc
        except ValueError as exc:
            raise SystemExit(str(exc)) from exc
        print("Witness stage complete.")
        if result.get("dry_run"):
            print(f"- Manifest (planned): {result['manifest_path']}")
            print(f"- Handoff manifest: {result['handoff_manifest_path']}")
            print("- (dry run; no file written)")
        else:
            v = result.get("bundle_sha256_verified")
            extra = f", bundle_sha256_verified={v}" if v is not None else ""
            print(f"- Manifest: {result['manifest_path']}{extra}")
        return

    if stage == "finish":
        try:
            result = run_finish_stage(cfg)
        except FileNotFoundError as exc:
            raise SystemExit(str(exc)) from exc
        except RuntimeError as exc:
            raise SystemExit(str(exc)) from exc
        print("Finish stage complete.")
        if result.get("dry_run"):
            print(f"- Manifest (planned): {result['manifest_path']}")
            print(f"- Witness manifest: {result['witness_manifest_path']}")
            print("- (dry run; no file written)")
        else:
            print(f"- Status: {result['status']}")
            print(f"- Manifest: {result['manifest_path']}")
        return

    if stage == "index":
        try:
            result = run_index_stage(cfg)
        except FileNotFoundError as exc:
            raise SystemExit(str(exc)) from exc
        except RuntimeError as exc:
            raise SystemExit(str(exc)) from exc
        print("Index stage complete.")
        if result.get("dry_run"):
            print(f"- Manifest (planned): {result['manifest_path']}")
            print(f"- JSONL (planned): {result['jsonl_path']}")
            print(f"- Finish manifest: {result['finish_manifest_path']}")
            print("- (dry run; no file written)")
        else:
            print(f"- Manifest: {result['manifest_path']}")
            print(f"- JSONL: {result['jsonl_path']}")
        return

    if stage == "digest":
        try:
            result = run_digest_stage(cfg)
        except FileNotFoundError as exc:
            raise SystemExit(str(exc)) from exc
        print("Digest stage complete.")
        if result.get("dry_run"):
            print(f"- Manifest (planned): {result['manifest_path']}")
            for k, p in sorted(result.get("targets", {}).items()):
                print(f"- {k}: {p}")
            print("- (dry run; no file written)")
        else:
            print(f"- aggregate_sha256: {result['aggregate_sha256']}")
            print(f"- Manifest: {result['manifest_path']}")
        return

    if stage == "pipeline":
        try:
            result = run_pipeline_stage(cfg)
        except PipelineError as exc:
            raise SystemExit(str(exc)) from exc.original
        except ValueError as exc:
            raise SystemExit(str(exc)) from exc
        print("Pipeline complete.")
        if result.get("dry_run"):
            print(f"- Stages (planned): {', '.join(result['stages_planned'])}")
            print("- (dry run; no stages executed)")
        else:
            print(f"- Stages executed: {', '.join(result['stages_run'])}")
        return

    print(f"Stage '{stage}' is scaffolded but not implemented yet.")
    print("Fill the corresponding module, then wire it into defectslerp.orchestration.cli.run_stage.")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="defectslerp")
    parser.add_argument("stage", choices=STAGES)
    parser.add_argument("--config", type=Path, default=Path("configs/base.yaml"))
    return parser


def main() -> None:
    args = build_parser().parse_args()
    run_stage(args.stage, args.config)


if __name__ == "__main__":
    main()
