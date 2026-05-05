import json
from pathlib import Path

import pytest

from defectslerp.orchestration.stats_stage import run_stats_stage


def test_run_stats_stage_dry_run(tmp_path: Path) -> None:
    cfg = {"paths": {"output_root": str(tmp_path / "out")}, "stats": {"dry_run": True}}
    result = run_stats_stage(cfg)
    assert result["dry_run"] is True
    assert not (tmp_path / "out" / "stats.json").exists()


def test_run_stats_stage_requires_eval(tmp_path: Path) -> None:
    cfg = {"paths": {"output_root": str(tmp_path / "empty")}, "stats": {"dry_run": False}}
    with pytest.raises(FileNotFoundError, match="No eval summaries"):
        run_stats_stage(cfg)


def test_run_stats_stage_single_eval_writes_csv_and_stats(tmp_path: Path) -> None:
    out = tmp_path / "outputs"
    ev = out / "eval"
    ev.mkdir(parents=True)
    summary = {
        "aggregate": {"n": 2, "macro_f1_mean": 0.8, "macro_f1_std": 0.0},
        "per_seed": [
            {"seed": 42, "macro_f1": 0.81, "accuracy": 0.9, "balanced_accuracy": 0.88},
            {"seed": 123, "macro_f1": 0.79, "accuracy": 0.89, "balanced_accuracy": 0.87},
        ],
    }
    (ev / "summary.json").write_text(json.dumps(summary), encoding="utf-8")

    cfg = {
        "paths": {"output_root": str(out)},
        "stats": {"dry_run": False, "primary_condition": "aggregate"},
        "experiment": {"mvp_seeds": [42, 123], "rq1_threshold_pp": 5.0, "rq2_threshold_pp": 2.0},
    }
    result = run_stats_stage(cfg)
    assert result["dry_run"] is False
    assert result["n_csv_rows"] == 2
    assert Path(result["stats_json"]).is_file()
    payload = json.loads(Path(result["stats_json"]).read_text(encoding="utf-8"))
    assert payload["comparisons"][0]["status"] == "skipped"
    assert "multi_condition" in payload["comparisons"][0]["reason"]


def test_run_stats_stage_paired_conditions(tmp_path: Path) -> None:
    out = tmp_path / "outputs"
    base = out / "eval" / "conditions"
    for cond, mf1 in [("E2", [0.50, 0.52]), ("E3", [0.58, 0.60])]:
        d = base / cond
        d.mkdir(parents=True)
        rows = []
        for seed, m in zip([42, 123], mf1, strict=True):
            rows.append(
                {"seed": seed, "macro_f1": m, "accuracy": 0.9, "balanced_accuracy": 0.88}
            )
        (d / "summary.json").write_text(
            json.dumps({"per_seed": rows, "aggregate": {"n": 2}}),
            encoding="utf-8",
        )

    cfg = {
        "paths": {"output_root": str(out)},
        "stats": {"dry_run": False, "pairs": [["E3", "E2"]]},
        "experiment": {"rq2_threshold_pp": 2.0},
    }
    result = run_stats_stage(cfg)
    payload = json.loads(Path(result["stats_json"]).read_text(encoding="utf-8"))
    comp = payload["comparisons"][0]
    assert comp["status"] == "ok"
    assert comp["effect"]["sign_consistent"] is True
    assert comp["seeds_paired"] == [42, 123]


def test_run_stats_stage_cpu_fallback_pair_and_skipped_e3(tmp_path: Path) -> None:
    out = tmp_path / "outputs"
    base = out / "eval" / "conditions"
    for cond, mf1 in [("E0", [0.50, 0.52, 0.54]), ("E2", [0.57, 0.58, 0.60])]:
        d = base / cond
        d.mkdir(parents=True)
        rows = []
        for seed, m in zip([42, 123, 2024], mf1, strict=True):
            rows.append(
                {"seed": seed, "macro_f1": m, "accuracy": 0.9, "balanced_accuracy": 0.88}
            )
        (d / "summary.json").write_text(
            json.dumps({"per_seed": rows, "aggregate": {"n": 3}}),
            encoding="utf-8",
        )

    cfg = {
        "paths": {"output_root": str(out)},
        "stats": {
            "dry_run": False,
            "pairs": [
                {"high": "E2", "baseline": "E0", "threshold_key": "rq1_threshold_pp"},
                {"high": "E3", "baseline": "E2", "threshold_key": "rq2_threshold_pp"},
            ],
        },
        "experiment": {"rq1_threshold_pp": 5.0, "rq2_threshold_pp": 2.0},
    }
    result = run_stats_stage(cfg)
    payload = json.loads(Path(result["stats_json"]).read_text(encoding="utf-8"))

    ok, skipped = payload["comparisons"]
    assert ok["high"] == "E2"
    assert ok["baseline"] == "E0"
    assert ok["status"] == "ok"
    assert ok["seeds_paired"] == [42, 123, 2024]
    assert skipped["high"] == "E3"
    assert skipped["status"] == "skipped"
    assert skipped["reason"] == "missing_condition_summary"
