import json
from pathlib import Path

import pytest

from defectslerp.orchestration.ack_stage import resolve_ack_root, run_ack_stage


def test_resolve_ack_root(tmp_path: Path) -> None:
    cfg = {"paths": {"output_root": str(tmp_path / "out")}, "ack": {}}
    assert resolve_ack_root(cfg) == tmp_path / "out" / "ack"


def test_run_ack_stage_dry_run(tmp_path: Path) -> None:
    cfg = {"paths": {"output_root": str(tmp_path / "out")}, "ack": {"dry_run": True}}
    result = run_ack_stage(cfg)
    assert result["dry_run"] is True
    assert "emit_manifest_path" in result


def test_run_ack_stage_missing_emit_raises(tmp_path: Path) -> None:
    out = tmp_path / "outputs"
    out.mkdir(parents=True)
    cfg = {"paths": {"output_root": str(out)}, "ack": {}}
    with pytest.raises(FileNotFoundError, match="emit"):
        run_ack_stage(cfg)


def test_run_ack_stage_bad_emit_status_raises(tmp_path: Path) -> None:
    out = tmp_path / "outputs"
    (out / "emit").mkdir(parents=True)
    (out / "emit" / "run_emit.json").write_text(
        json.dumps({"status": "draft", "ci_ready": True}),
        encoding="utf-8",
    )
    cfg = {"paths": {"output_root": str(out)}, "emit": {}, "ack": {}}
    with pytest.raises(RuntimeError, match="status"):
        run_ack_stage(cfg)


def test_run_ack_stage_not_ci_ready_raises(tmp_path: Path) -> None:
    out = tmp_path / "outputs"
    (out / "emit").mkdir(parents=True)
    (out / "emit" / "run_emit.json").write_text(
        json.dumps({"status": "emitted", "ci_ready": False}),
        encoding="utf-8",
    )
    cfg = {"paths": {"output_root": str(out)}, "emit": {}, "ack": {}}
    with pytest.raises(RuntimeError, match="ci_ready"):
        run_ack_stage(cfg)


def test_run_ack_stage_ok(tmp_path: Path) -> None:
    out = tmp_path / "outputs"
    (out / "emit").mkdir(parents=True)
    (out / "emit" / "run_emit.json").write_text(
        json.dumps(
            {
                "status": "emitted",
                "ci_ready": True,
                "digest_aggregate_sha256": "b" * 64,
            }
        ),
        encoding="utf-8",
    )
    cfg = {"paths": {"output_root": str(out)}, "seed": 9, "experiment": {"tier": "tier0"}, "emit": {}, "ack": {}}
    result = run_ack_stage(cfg)
    assert result["status"] == "acknowledged"
    data = json.loads(Path(result["manifest_path"]).read_text(encoding="utf-8"))
    assert data["status"] == "acknowledged"
    assert data["ci_ready"] is True
