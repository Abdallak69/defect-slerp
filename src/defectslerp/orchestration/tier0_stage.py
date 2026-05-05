"""Tier-0 condition/seed closure orchestration."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

from defectslerp.orchestration.classify_stage import run_classify_stage
from defectslerp.orchestration.evaluate_stage import run_evaluate_stage


def tier0_conditions(cfg: dict[str, Any]) -> list[str]:
    exp = cfg.get("experiment", {})
    raw = exp.get("conditions") or ["E0", "E2", "E3"]
    return [str(item).upper() for item in raw]


def tier0_seeds(cfg: dict[str, Any]) -> list[int]:
    exp = cfg.get("experiment", {})
    return [int(seed) for seed in exp.get("mvp_seeds", [42, 123, 2024])]


def run_tier0_stage(cfg: dict[str, Any]) -> dict[str, Any]:
    """Run condition-specific classify/evaluate for the Tier-0 matrix."""
    tcfg = cfg.get("tier0", {})
    conditions = tier0_conditions(cfg)
    seeds = tier0_seeds(cfg)
    output_root = Path(cfg.get("paths", {}).get("output_root", "outputs"))

    planned = [
        {"condition": condition, "seed": seed}
        for condition in conditions
        for seed in seeds
    ]
    if tcfg.get("dry_run", False):
        return {
            "dry_run": True,
            "conditions": conditions,
            "seeds": seeds,
            "planned": planned,
            "eval_conditions_root": (output_root / "eval" / "conditions").as_posix(),
        }

    classify_results: list[dict[str, Any]] = []
    evaluate_results: list[dict[str, Any]] = []
    for condition in conditions:
        for seed in seeds:
            run_cfg = deepcopy(cfg)
            run_cfg["seed"] = seed
            run_cfg.setdefault("diffusion", {})["seed"] = seed
            run_cfg.setdefault("experiment", {})["active_condition"] = condition
            run_cfg.setdefault("classifier", {})["condition"] = condition
            classify_results.append(run_classify_stage(run_cfg))

        eval_cfg = deepcopy(cfg)
        eval_cfg.setdefault("experiment", {})["active_condition"] = condition
        eval_cfg.setdefault("evaluation", {})["condition"] = condition
        eval_cfg["evaluation"]["seeds"] = seeds
        evaluate_results.append(run_evaluate_stage(eval_cfg))

    return {
        "dry_run": False,
        "conditions": conditions,
        "seeds": seeds,
        "n_classify_runs": len(classify_results),
        "n_evaluate_runs": len(evaluate_results),
        "classify_results": classify_results,
        "evaluate_results": evaluate_results,
        "eval_conditions_root": (output_root / "eval" / "conditions").as_posix(),
    }
