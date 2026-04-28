import pytest

from defectslerp.orchestration.pipeline_stage import (
    DEFAULT_STAGE_ORDER,
    PipelineError,
    run_pipeline_stage,
)


def test_pipeline_dry_run_lists_stages() -> None:
    cfg = {"pipeline": {"dry_run": True, "skip": ["lora", "paper"]}}
    result = run_pipeline_stage(cfg)
    assert result["dry_run"] is True
    assert "lora" not in result["stages_planned"]
    assert "paper" not in result["stages_planned"]
    assert "data" in result["stages_planned"]


def test_pipeline_unknown_stage_raises() -> None:
    cfg = {"pipeline": {"dry_run": False, "stages": ["data", "not_a_real_stage"]}}
    with pytest.raises(ValueError, match="Unknown pipeline"):
        run_pipeline_stage(cfg)


def test_pipeline_default_order() -> None:
    assert DEFAULT_STAGE_ORDER[0] == "data"
    assert DEFAULT_STAGE_ORDER[-1] == "digest"


def test_pipeline_error_wraps_exception(monkeypatch: pytest.MonkeyPatch) -> None:
    import defectslerp.orchestration.pipeline_stage as ps

    def _boom(_cfg: dict) -> dict:
        raise RuntimeError("simulated failure")

    monkeypatch.setattr(ps, "run_data_stage", _boom)

    with pytest.raises(PipelineError, match="data"):
        run_pipeline_stage({"pipeline": {"dry_run": False, "stages": ["data"]}})
