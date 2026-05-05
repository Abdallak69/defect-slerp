"""Aggregate classifier metrics across seeds (Tier 0 evaluate stage)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from defectslerp.eval.metrics import aggregate_results


def _eval_cfg(cfg: dict[str, Any]) -> dict[str, Any]:
    return cfg.get("evaluation", {})


def resolve_evaluation_seeds(cfg: dict[str, Any]) -> list[int]:
    """Use ``evaluation.seeds`` when set; explicit null falls back to ``mvp_seeds``."""
    ev = _eval_cfg(cfg)
    exp = cfg.get("experiment", {})
    default = [int(s) for s in exp.get("mvp_seeds", [cfg.get("seed", 42)])]
    if "seeds" not in ev or ev.get("seeds") is None:
        return default
    return [int(s) for s in ev["seeds"]]


def active_evaluation_condition(cfg: dict[str, Any]) -> str | None:
    ev = _eval_cfg(cfg)
    exp = cfg.get("experiment", {})
    raw = ev.get("condition") or exp.get("active_condition")
    return str(raw).upper() if raw else None


def classify_metrics_path(cfg: dict[str, Any], seed: int) -> Path:
    root = Path(cfg.get("paths", {}).get("output_root", "outputs"))
    condition = active_evaluation_condition(cfg)
    if condition:
        return root / "classify" / "conditions" / condition / f"seed_{seed}" / "metrics.json"
    return root / "classify" / f"seed_{seed}" / "metrics.json"


def extract_seed_result(metrics_payload: dict[str, Any]) -> dict[str, Any]:
    """Flatten ``test_metrics`` plus seed for ``aggregate_results``."""
    tm = metrics_payload.get("test_metrics", {})
    out: dict[str, Any] = {
        "seed": int(metrics_payload.get("seed", -1)),
        "macro_f1": float(tm.get("macro_f1", 0.0)),
        "accuracy": float(tm.get("accuracy", 0.0)),
        "balanced_accuracy": float(tm.get("balanced_accuracy", 0.0)),
    }
    if tm.get("auroc_ovr_macro") is not None:
        out["auroc_ovr_macro"] = float(tm["auroc_ovr_macro"])
    return out


def run_evaluate_stage(cfg: dict[str, Any]) -> dict[str, Any]:
    """Load per-seed ``outputs/classify/seed_*/metrics.json`` and aggregate test scores."""
    output_root = Path(cfg.get("paths", {}).get("output_root", "outputs"))
    condition = active_evaluation_condition(cfg)
    out_dir = output_root / "eval" / "conditions" / condition if condition else output_root / "eval"
    seeds = resolve_evaluation_seeds(cfg)
    exp = cfg.get("experiment", {})

    if _eval_cfg(cfg).get("dry_run", False):
        return {
            "dry_run": True,
            "seeds_requested": seeds,
            "paths": [classify_metrics_path(cfg, s).as_posix() for s in seeds],
            "out_dir": out_dir.as_posix(),
        }

    loaded: list[dict[str, Any]] = []
    missing: list[int] = []

    for seed in seeds:
        path = classify_metrics_path(cfg, seed)
        if not path.is_file():
            missing.append(seed)
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        loaded.append(extract_seed_result(payload))

    if not loaded:
        raise FileNotFoundError(
            "No classify metrics found for the requested seeds. "
            f"Missing: {missing or seeds}. Run `make classify` (for each seed / config) first."
        )

    aggregated = aggregate_results(loaded)

    summary = {
        "tier": exp.get("tier", "tier0"),
        "condition": condition,
        "conditions_target": exp.get("conditions", []),
        "seeds_requested": seeds,
        "seeds_loaded": [r["seed"] for r in loaded],
        "seeds_missing": missing,
        "rq1_threshold_pp": float(exp.get("rq1_threshold_pp", 5.0)),
        "rq2_threshold_pp": float(exp.get("rq2_threshold_pp", 2.0)),
        "note": (
            "Cross-condition paired tests (e.g. E3 vs E2) require separate metrics per condition; "
            "this summary aggregates the current single-condition classify runs per seed."
        ),
        "per_seed": loaded,
        "aggregate": aggregated,
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "summary.json"
    out_path.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")

    return {
        "dry_run": False,
        "out_dir": out_dir.as_posix(),
        "summary_path": out_path.as_posix(),
        "condition": condition,
        "n_seeds": aggregated["n"],
        "macro_f1_mean": aggregated["macro_f1_mean"],
        "macro_f1_std": aggregated["macro_f1_std"],
        "missing_seeds": missing,
    }
