from pathlib import Path

from defectslerp.orchestration.tier0_stage import run_tier0_stage, tier0_conditions, tier0_seeds


def test_tier0_stage_dry_run(tmp_path: Path) -> None:
    cfg = {
        "paths": {"output_root": str(tmp_path / "outputs")},
        "experiment": {"conditions": ["E0", "E2"], "mvp_seeds": [42, 123]},
        "tier0": {"dry_run": True},
    }
    result = run_tier0_stage(cfg)
    assert result["dry_run"] is True
    assert len(result["planned"]) == 4
    assert tier0_conditions(cfg) == ["E0", "E2"]
    assert tier0_seeds(cfg) == [42, 123]


def test_tier0_stage_calls_condition_seed_matrix(tmp_path: Path, monkeypatch) -> None:
    import defectslerp.orchestration.tier0_stage as stage

    seen_classify: list[tuple[str, int]] = []
    seen_eval: list[str] = []

    def fake_classify(cfg: dict):
        seen_classify.append((cfg["classifier"]["condition"], cfg["seed"]))
        return {"condition": cfg["classifier"]["condition"], "seed": cfg["seed"]}

    def fake_evaluate(cfg: dict):
        seen_eval.append(cfg["evaluation"]["condition"])
        return {"condition": cfg["evaluation"]["condition"]}

    monkeypatch.setattr(stage, "run_classify_stage", fake_classify)
    monkeypatch.setattr(stage, "run_evaluate_stage", fake_evaluate)

    cfg = {
        "paths": {"output_root": str(tmp_path / "outputs")},
        "experiment": {"conditions": ["E0", "E3"], "mvp_seeds": [7]},
        "tier0": {"dry_run": False},
    }
    result = run_tier0_stage(cfg)
    assert result["n_classify_runs"] == 2
    assert seen_classify == [("E0", 7), ("E3", 7)]
    assert seen_eval == ["E0", "E3"]
