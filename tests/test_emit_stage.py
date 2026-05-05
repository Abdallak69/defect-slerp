import json
from pathlib import Path

import pytest

from defectslerp.orchestration.emit_stage import resolve_emit_root, run_emit_stage


def test_resolve_emit_root(tmp_path: Path) -> None:
    cfg = {"paths": {"output_root": str(tmp_path / "out")}, "emit": {}}
    assert resolve_emit_root(cfg) == tmp_path / "out" / "emit"


def test_run_emit_stage_dry_run(tmp_path: Path) -> None:
    cfg = {"paths": {"output_root": str(tmp_path / "out")}, "emit": {"dry_run": True}}
    result = run_emit_stage(cfg)
    assert result["dry_run"] is True
    assert "lock_manifest_path" in result


def test_run_emit_stage_missing_lock_raises(tmp_path: Path) -> None:
    out = tmp_path / "outputs"
    out.mkdir(parents=True)
    cfg = {"paths": {"output_root": str(out)}, "emit": {}}
    with pytest.raises(FileNotFoundError, match="lock"):
        run_emit_stage(cfg)


def test_run_emit_stage_bad_lock_status_raises(tmp_path: Path) -> None:
    out = tmp_path / "outputs"
    (out / "lock").mkdir(parents=True)
    (out / "lock" / "run_lock.json").write_text(
        json.dumps({"status": "pending"}),
        encoding="utf-8",
    )
    cfg = {"paths": {"output_root": str(out)}, "lock": {}, "emit": {}}
    with pytest.raises(RuntimeError, match="status"):
        run_emit_stage(cfg)


def test_run_emit_stage_ok(tmp_path: Path) -> None:
    out = tmp_path / "outputs"
    (out / "lock").mkdir(parents=True)
    (out / "lock" / "run_lock.json").write_text(
        json.dumps(
            {
                "status": "locked",
                "digest_aggregate_sha256": "a" * 64,
                "digest_manifest_path": "/x/digest.json",
                "recomputed_aggregate_sha256": "a" * 64,
            }
        ),
        encoding="utf-8",
    )
    cfg = {"paths": {"output_root": str(out)}, "seed": 3, "experiment": {"tier": "tier0"}, "lock": {}, "emit": {}}
    result = run_emit_stage(cfg)
    assert result["status"] == "emitted"
    assert result["ci_ready"] is True
    data = json.loads(Path(result["manifest_path"]).read_text(encoding="utf-8"))
    assert data["status"] == "emitted"
    assert data["digest_aggregate_sha256"] == "a" * 64
