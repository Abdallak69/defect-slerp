import json
from pathlib import Path

from defectslerp.orchestration.complete_stage import resolve_complete_root, run_complete_stage


def test_resolve_complete_root(tmp_path: Path) -> None:
    cfg = {"paths": {"output_root": str(tmp_path / "out")}, "complete": {}}
    assert resolve_complete_root(cfg) == tmp_path / "out" / "complete"


def test_run_complete_stage_dry_run(tmp_path: Path) -> None:
    cfg = {"paths": {"output_root": str(tmp_path / "out")}, "complete": {"dry_run": True}}
    result = run_complete_stage(cfg)
    assert result["dry_run"] is True


def test_run_complete_stage_writes_stamp(tmp_path: Path) -> None:
    out = tmp_path / "outputs"
    paper = tmp_path / "paper"
    (out / "eval").mkdir(parents=True)
    (out / "eval" / "summary.json").write_text("{}", encoding="utf-8")
    (out / "stats.json").write_text("{}", encoding="utf-8")
    (out / "results.csv").write_text("a\n1\n", encoding="utf-8")
    vr = out / "verify"
    vr.mkdir(parents=True)
    (vr / "verify_report.json").write_text(json.dumps({"pass": True}), encoding="utf-8")

    cfg = {
        "paths": {"output_root": str(out), "paper_root": str(paper)},
        "experiment": {"tier": "tier0"},
        "figures": {},
        "complete": {"dry_run": False},
        "seed": 99,
    }
    result = run_complete_stage(cfg)
    data = json.loads(Path(result["stamp_path"]).read_text(encoding="utf-8"))
    assert data["config_seed"] == 99
    assert data["verify_pass"] is True
    assert data["artifacts_present"]["eval_summary"] is True
    assert result["n_artifacts_present"] >= 3
    assert data["n_artifacts_total"] == len(data["artifacts_present"])
    assert result["n_artifacts_total"] == data["n_artifacts_total"]


def test_run_complete_stage_cpu_uses_condition_summaries(tmp_path: Path) -> None:
    out = tmp_path / "outputs"
    paper = tmp_path / "paper"
    (out / "eval" / "conditions" / "E0").mkdir(parents=True)
    (out / "eval" / "conditions" / "E2").mkdir(parents=True)
    (out / "eval" / "conditions" / "E0" / "summary.json").write_text("{}", encoding="utf-8")
    (out / "eval" / "conditions" / "E2" / "summary.json").write_text("{}", encoding="utf-8")

    cfg = {
        "paths": {"output_root": str(out), "paper_root": str(paper)},
        "experiment": {"submission_mode": "cpu_fallback", "conditions": ["E0", "E2"]},
        "verify": {"cpu_submission": True},
        "complete": {"dry_run": False},
    }

    result = run_complete_stage(cfg)
    data = json.loads(Path(result["stamp_path"]).read_text(encoding="utf-8"))

    assert "eval_summary" not in data["artifacts_present"]
    assert data["artifacts_present"]["eval_condition_E0_summary"] is True
    assert data["artifacts_present"]["eval_condition_E2_summary"] is True
