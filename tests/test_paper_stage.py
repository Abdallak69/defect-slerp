import json
from pathlib import Path

from defectslerp.orchestration.paper_stage import run_paper_stage


def test_run_paper_stage_dry_run(tmp_path: Path) -> None:
    cfg = {
        "paths": {"output_root": str(tmp_path / "out"), "paper_root": str(tmp_path / "paper")},
        "paper": {"dry_run": True},
        "experiment": {"mvp_seeds": [42]},
    }
    result = run_paper_stage(cfg)
    assert result["dry_run"] is True
    assert not (tmp_path / "paper" / "sections").exists()


def test_run_paper_stage_writes_artifacts(tmp_path: Path) -> None:
    out = tmp_path / "outputs"
    eval_dir = out / "eval"
    eval_dir.mkdir(parents=True)
    summary = {
        "tier": "tier0",
        "per_seed": [
            {"seed": 42, "macro_f1": 0.8, "accuracy": 0.85, "balanced_accuracy": 0.82},
        ],
        "aggregate": {"n": 1, "macro_f1_mean": 0.8, "macro_f1_std": 0.0},
    }
    (eval_dir / "summary.json").write_text(json.dumps(summary), encoding="utf-8")

    paper_root = tmp_path / "paper"
    cfg = {
        "paths": {"output_root": str(out), "paper_root": str(paper_root)},
        "paper": {"dry_run": False},
        "experiment": {"mvp_seeds": [42], "tier": "tier0"},
    }

    result = run_paper_stage(cfg)
    assert result["dry_run"] is False
    assert result["eval_summary_used"] is True
    assert (paper_root / "sections" / "introduction.md").is_file()
    assert (paper_root / "tables" / "main_metrics.md").is_file()
    assert (paper_root / "generated" / "build_manifest.json").is_file()
