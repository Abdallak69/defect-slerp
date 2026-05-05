import json
from pathlib import Path

import pytest

from defectslerp.orchestration.evaluate_stage import (
    active_evaluation_condition,
    classify_metrics_path,
    extract_seed_result,
    resolve_evaluation_seeds,
    run_evaluate_stage,
)


def test_resolve_evaluation_seeds_defaults_to_mvp() -> None:
    cfg = {
        "seed": 1,
        "evaluation": {},
        "experiment": {"mvp_seeds": [42, 123]},
    }
    assert resolve_evaluation_seeds(cfg) == [42, 123]


def test_resolve_evaluation_seeds_explicit_list() -> None:
    cfg = {"evaluation": {"seeds": [7, 9]}, "experiment": {"mvp_seeds": [42]}}
    assert resolve_evaluation_seeds(cfg) == [7, 9]


def test_resolve_evaluation_seeds_null_uses_mvp() -> None:
    cfg = {"evaluation": {"seeds": None}, "experiment": {"mvp_seeds": [99]}}
    assert resolve_evaluation_seeds(cfg) == [99]


def test_extract_seed_result() -> None:
    payload = {"seed": 42, "test_metrics": {"macro_f1": 0.8, "accuracy": 0.9, "balanced_accuracy": 0.85}}
    flat = extract_seed_result(payload)
    assert flat["seed"] == 42
    assert flat["macro_f1"] == pytest.approx(0.8)


def test_run_evaluate_stage_aggregate(tmp_path: Path) -> None:
    out = tmp_path / "outputs"
    for seed, f1 in [(42, 0.7), (123, 0.72)]:
        d = out / "classify" / f"seed_{seed}"
        d.mkdir(parents=True)
        payload = {
            "seed": seed,
            "test_metrics": {"macro_f1": f1, "accuracy": 0.8, "balanced_accuracy": 0.75},
        }
        (d / "metrics.json").write_text(json.dumps(payload), encoding="utf-8")

    cfg = {
        "paths": {"output_root": str(out)},
        "evaluation": {"seeds": [42, 123]},
        "experiment": {"tier": "tier0", "mvp_seeds": [42, 123]},
    }

    result = run_evaluate_stage(cfg)
    assert result["n_seeds"] == 2
    assert result["macro_f1_mean"] == pytest.approx(0.71)
    summary_path = Path(result["summary_path"])
    assert summary_path.is_file()
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["aggregate"]["n"] == 2


def test_run_evaluate_stage_partial_missing(tmp_path: Path) -> None:
    out = tmp_path / "outputs"
    d = out / "classify" / "seed_42"
    d.mkdir(parents=True)
    (d / "metrics.json").write_text(
        json.dumps(
            {
                "seed": 42,
                "test_metrics": {"macro_f1": 0.6, "accuracy": 0.7, "balanced_accuracy": 0.65},
            }
        ),
        encoding="utf-8",
    )

    cfg = {
        "paths": {"output_root": str(out)},
        "evaluation": {"seeds": [42, 999]},
        "experiment": {},
    }

    result = run_evaluate_stage(cfg)
    assert result["n_seeds"] == 1
    assert result["missing_seeds"] == [999]


def test_classify_metrics_path() -> None:
    cfg = {"paths": {"output_root": "outputs"}}
    assert classify_metrics_path(cfg, 42) == Path("outputs/classify/seed_42/metrics.json")


def test_condition_evaluate_writes_condition_summary(tmp_path: Path) -> None:
    out = tmp_path / "outputs"
    d = out / "classify" / "conditions" / "E3" / "seed_42"
    d.mkdir(parents=True)
    (d / "metrics.json").write_text(
        json.dumps(
            {
                "seed": 42,
                "condition": "E3",
                "test_metrics": {"macro_f1": 0.6, "accuracy": 0.7, "balanced_accuracy": 0.65},
            }
        ),
        encoding="utf-8",
    )

    cfg = {
        "paths": {"output_root": str(out)},
        "evaluation": {"condition": "E3", "seeds": [42]},
        "experiment": {},
    }
    assert active_evaluation_condition(cfg) == "E3"
    assert classify_metrics_path(cfg, 42) == d / "metrics.json"
    result = run_evaluate_stage(cfg)
    assert Path(result["summary_path"]) == out / "eval" / "conditions" / "E3" / "summary.json"


def test_run_evaluate_stage_dry_run(tmp_path: Path) -> None:
    cfg = {
        "paths": {"output_root": str(tmp_path / "outputs")},
        "evaluation": {"dry_run": True},
        "experiment": {"mvp_seeds": [42]},
    }
    result = run_evaluate_stage(cfg)
    assert result["dry_run"] is True
