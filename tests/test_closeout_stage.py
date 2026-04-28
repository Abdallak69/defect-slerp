import json
from pathlib import Path

import pytest

from defectslerp.orchestration.closeout_stage import resolve_closeout_root, run_closeout_stage


def test_resolve_closeout_root(tmp_path: Path) -> None:
    cfg = {"paths": {"output_root": str(tmp_path / "out")}, "closeout": {}}
    assert resolve_closeout_root(cfg) == tmp_path / "out" / "closeout"


def test_run_closeout_stage_dry_run(tmp_path: Path) -> None:
    cfg = {"paths": {"output_root": str(tmp_path / "out")}, "closeout": {"dry_run": True}}
    result = run_closeout_stage(cfg)
    assert result["dry_run"] is True
    assert "manifest_path" in result


def test_run_closeout_stage_writes_without_publish(tmp_path: Path) -> None:
    out = tmp_path / "outputs"
    out.mkdir(parents=True)
    cfg = {"paths": {"output_root": str(out)}, "closeout": {}}
    result = run_closeout_stage(cfg)
    assert result["dry_run"] is False
    assert result["catalog_complete"] is None
    data = json.loads(Path(result["manifest_path"]).read_text(encoding="utf-8"))
    assert data["publish_manifest_path"] is None


def test_run_closeout_stage_embeds_publish(tmp_path: Path) -> None:
    out = tmp_path / "outputs"
    (out / "publish").mkdir(parents=True)
    (out / "publish" / "run_publish.json").write_text(
        json.dumps({"n_present": 3, "n_total": 10, "strict": False}),
        encoding="utf-8",
    )
    cfg = {"paths": {"output_root": str(out)}, "publish": {}, "closeout": {}}
    result = run_closeout_stage(cfg)
    assert result["catalog_complete"] is False
    data = json.loads(Path(result["manifest_path"]).read_text(encoding="utf-8"))
    assert data["publish_catalog"] == {"n_present": 3, "n_total": 10, "strict": False}


def test_run_closeout_stage_require_publish(tmp_path: Path) -> None:
    out = tmp_path / "outputs"
    out.mkdir(parents=True)
    cfg = {"paths": {"output_root": str(out)}, "closeout": {"require_publish_manifest": True}}
    with pytest.raises(FileNotFoundError, match="publish"):
        run_closeout_stage(cfg)


def test_run_closeout_stage_require_full_catalog(tmp_path: Path) -> None:
    out = tmp_path / "outputs"
    (out / "publish").mkdir(parents=True)
    (out / "publish" / "run_publish.json").write_text(
        json.dumps({"n_present": 1, "n_total": 5}),
        encoding="utf-8",
    )
    cfg = {"paths": {"output_root": str(out)}, "publish": {}, "closeout": {"require_full_catalog": True}}
    with pytest.raises(RuntimeError, match="require_full_catalog"):
        run_closeout_stage(cfg)


def test_run_closeout_stage_full_catalog_ok(tmp_path: Path) -> None:
    out = tmp_path / "outputs"
    (out / "publish").mkdir(parents=True)
    (out / "publish" / "run_publish.json").write_text(
        json.dumps({"n_present": 4, "n_total": 4}),
        encoding="utf-8",
    )
    cfg = {"paths": {"output_root": str(out)}, "publish": {}, "closeout": {"require_full_catalog": True}}
    result = run_closeout_stage(cfg)
    assert result["catalog_complete"] is True
