import json
from pathlib import Path

import pytest

from defectslerp.orchestration.finish_stage import resolve_finish_root, run_finish_stage


def test_resolve_finish_root(tmp_path: Path) -> None:
    cfg = {"paths": {"output_root": str(tmp_path / "out")}, "finish": {}}
    assert resolve_finish_root(cfg) == tmp_path / "out" / "finish"


def test_run_finish_stage_dry_run(tmp_path: Path) -> None:
    cfg = {"paths": {"output_root": str(tmp_path / "out")}, "finish": {"dry_run": True}}
    result = run_finish_stage(cfg)
    assert result["dry_run"] is True
    assert "witness_manifest_path" in result


def test_run_finish_stage_missing_witness_raises(tmp_path: Path) -> None:
    out = tmp_path / "outputs"
    out.mkdir(parents=True)
    (out / "witness").mkdir(parents=True)
    cfg = {"paths": {"output_root": str(out)}, "witness": {}, "finish": {}}
    with pytest.raises(FileNotFoundError, match="witness"):
        run_finish_stage(cfg)


def test_run_finish_stage_requires_verified(tmp_path: Path) -> None:
    out = tmp_path / "outputs"
    (out / "witness").mkdir(parents=True)
    (out / "witness" / "run_witness.json").write_text(
        json.dumps({"bundle_sha256_verified": False}),
        encoding="utf-8",
    )
    cfg = {"paths": {"output_root": str(out)}, "witness": {}, "finish": {}}
    with pytest.raises(RuntimeError, match="bundle_sha256_verified"):
        run_finish_stage(cfg)


def test_run_finish_stage_ok(tmp_path: Path) -> None:
    out = tmp_path / "outputs"
    (out / "witness").mkdir(parents=True)
    (out / "witness" / "run_witness.json").write_text(
        json.dumps({"bundle_sha256_verified": True, "handoff_dest_dir": "/x"}),
        encoding="utf-8",
    )
    cfg = {"paths": {"output_root": str(out)}, "witness": {}, "finish": {}}
    result = run_finish_stage(cfg)
    assert result["status"] == "complete"
    data = json.loads(Path(result["manifest_path"]).read_text(encoding="utf-8"))
    assert data["status"] == "complete"
