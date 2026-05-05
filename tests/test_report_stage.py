import json
from pathlib import Path

from defectslerp.orchestration.report_stage import run_report_stage


def test_run_report_stage_dry_run(tmp_path: Path) -> None:
    cfg = {
        "paths": {"output_root": str(tmp_path / "out"), "paper_root": str(tmp_path / "paper")},
        "report": {"dry_run": True},
        "experiment": {"mvp_seeds": [42], "tier": "tier0"},
        "seed": 42,
    }
    result = run_report_stage(cfg)
    assert result["dry_run"] is True
    assert not (tmp_path / "out" / "report").exists()


def test_run_report_stage_writes_index_and_summary(tmp_path: Path) -> None:
    out = tmp_path / "outputs"
    (out / "eval").mkdir(parents=True)
    eval_summary = {
        "aggregate": {"n": 2, "macro_f1_mean": 0.75, "macro_f1_std": 0.05},
        "seeds_missing": [],
    }
    (out / "eval" / "summary.json").write_text(json.dumps(eval_summary), encoding="utf-8")
    filt = out / "filter" / "seed_42"
    filt.mkdir(parents=True)
    (filt / "summary.json").write_text(
        json.dumps({"seed": 42, "pass_rate": 0.42, "images": 10}),
        encoding="utf-8",
    )

    paper = tmp_path / "paper"
    gen = paper / "generated"
    gen.mkdir(parents=True)
    (gen / "build_manifest.json").write_text(
        json.dumps({"artifacts": [{"path": "x"}], "eval_summary_loaded": True}),
        encoding="utf-8",
    )
    (out / "manifest.json").write_text(json.dumps({"seed": 42}), encoding="utf-8")

    cfg = {
        "paths": {"output_root": str(out), "paper_root": str(paper)},
        "report": {"dry_run": False},
        "experiment": {"mvp_seeds": [42], "tier": "tier0"},
        "seed": 42,
    }
    result = run_report_stage(cfg)
    assert result["dry_run"] is False
    assert result["eval_present"] is True
    assert result["paper_manifest_present"] is True
    idx = Path(result["index_path"])
    assert idx.read_text(encoding="utf-8").startswith("# Defect SLERP run report")
    sm = json.loads(Path(result["summary_path"]).read_text(encoding="utf-8"))
    assert sm["eval_summary_loaded"] is True
    assert sm["filter_summary_path"] is not None
    assert sm["paper_manifest_path"] is not None
    assert sm["run_manifest_path"] is not None


def test_run_report_stage_uses_latest_quality_summary(tmp_path: Path) -> None:
    out = tmp_path / "outputs"
    (out / "quality").mkdir(parents=True)
    latest_metrics_path = out / "quality" / "seed_42" / "vae_only" / "quality_metrics.json"
    latest = {
        "seed": 42,
        "mode": "vae_only",
        "rq3": {"supported": True},
        "clip": {"mean": 0.31},
        "fid": {"real_synthetic": 12.5},
    }
    (out / "quality" / "summary.json").write_text(
        json.dumps({"latest": latest, "latest_metrics_path": latest_metrics_path.as_posix()}),
        encoding="utf-8",
    )

    cfg = {
        "paths": {"output_root": str(out), "paper_root": str(tmp_path / "paper")},
        "report": {"dry_run": False},
        "quality": {"seed": 123, "mode": "diffusion"},
        "experiment": {"mvp_seeds": [42], "tier": "tier0"},
        "seed": 123,
    }
    result = run_report_stage(cfg)

    idx = Path(result["index_path"]).read_text(encoding="utf-8")
    assert "RQ3 supported:** `True`" in idx
    sm = json.loads(Path(result["summary_path"]).read_text(encoding="utf-8"))
    assert sm["rq3_supported"] is True
    assert sm["quality_metrics_path"] == latest_metrics_path.as_posix()
