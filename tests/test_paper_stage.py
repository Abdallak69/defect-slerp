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


def test_run_paper_stage_cpu_fallback_language_and_quality_rows(tmp_path: Path) -> None:
    out = tmp_path / "outputs"
    eval_conditions = out / "eval" / "conditions"
    for condition, score in [("E0", 0.70), ("E2", 0.76)]:
        path = eval_conditions / condition
        path.mkdir(parents=True)
        (path / "summary.json").write_text(
            json.dumps(
                {
                    "per_seed": [
                        {
                            "seed": 42,
                            "macro_f1": score,
                            "accuracy": score,
                            "balanced_accuracy": score,
                        }
                    ],
                    "aggregate": {"n": 1, "macro_f1_mean": score, "macro_f1_std": 0.0},
                }
            ),
            encoding="utf-8",
        )
    (out / "results.csv").write_text(
        "condition,seed,macro_f1,accuracy,balanced_accuracy,auroc_ovr_macro\n"
        "E0,42,0.70,0.70,0.70,\n"
        "E2,42,0.76,0.76,0.76,\n",
        encoding="utf-8",
    )
    q = out / "quality" / "seed_42" / "vae_only"
    q.mkdir(parents=True)
    (q / "quality_metrics.json").write_text(
        json.dumps(
            {
                "seed": 42,
                "mode": "vae_only",
                "n_synthetic": 2,
                "n_real": 1,
                "fid": {"real_synthetic": 10.0, "real_real_floor": 8.0},
                "kid": {"real_synthetic": 0.1},
                "clip": {"mean": 0.3},
                "rq3": {"supported": True},
            }
        ),
        encoding="utf-8",
    )

    paper_root = tmp_path / "paper"
    cfg = {
        "paths": {"output_root": str(out), "paper_root": str(paper_root)},
        "quality": {"mode": "vae_only"},
        "paper": {"dry_run": False},
        "experiment": {
            "mvp_seeds": [42],
            "tier": "tier0",
            "submission_mode": "cpu_fallback",
            "conditions": ["E0", "E2"],
        },
    }
    run_paper_stage(cfg)

    intro = (paper_root / "sections" / "introduction.md").read_text(encoding="utf-8")
    results = (paper_root / "sections" / "results.md").read_text(encoding="utf-8")
    quality_table = (paper_root / "tables" / "quality_metrics.md").read_text(encoding="utf-8")
    main_table = (paper_root / "tables" / "main_metrics.md").read_text(encoding="utf-8")
    assert "CPU-only fallback" in intro
    assert "E2 macro-F1" in results
    assert "E3" not in results
    assert "Diffusion-conditioned comparisons are outside this submission" in results
    assert "| 42 | vae_only |" in quality_table
    assert "Mean macro-F1 by condition" in main_table
