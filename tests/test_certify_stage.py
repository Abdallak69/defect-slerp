import json
from pathlib import Path

import pytest

from defectslerp.orchestration.certify_stage import resolve_certify_root, run_certify_stage


def test_resolve_certify_root(tmp_path: Path) -> None:
    cfg = {"paths": {"output_root": str(tmp_path / "out")}, "certify": {}}
    assert resolve_certify_root(cfg) == tmp_path / "out" / "certify"


def test_run_certify_stage_dry_run(tmp_path: Path) -> None:
    cfg = {"paths": {"output_root": str(tmp_path / "out")}, "certify": {"dry_run": True}}
    result = run_certify_stage(cfg)
    assert result["dry_run"] is True
    assert "ack_manifest_path" in result


def test_run_certify_stage_missing_ack_raises(tmp_path: Path) -> None:
    out = tmp_path / "outputs"
    out.mkdir(parents=True)
    cfg = {"paths": {"output_root": str(out)}, "certify": {}}
    with pytest.raises(FileNotFoundError, match="ack"):
        run_certify_stage(cfg)


def test_run_certify_stage_bad_ack_status_raises(tmp_path: Path) -> None:
    out = tmp_path / "outputs"
    (out / "ack").mkdir(parents=True)
    (out / "ack" / "run_ack.json").write_text(
        json.dumps({"status": "pending", "ci_ready": True}),
        encoding="utf-8",
    )
    cfg = {"paths": {"output_root": str(out)}, "ack": {}, "certify": {}}
    with pytest.raises(RuntimeError, match="status"):
        run_certify_stage(cfg)


def test_run_certify_stage_not_ci_ready_raises(tmp_path: Path) -> None:
    out = tmp_path / "outputs"
    (out / "ack").mkdir(parents=True)
    (out / "ack" / "run_ack.json").write_text(
        json.dumps({"status": "acknowledged", "ci_ready": False}),
        encoding="utf-8",
    )
    cfg = {"paths": {"output_root": str(out)}, "ack": {}, "certify": {}}
    with pytest.raises(RuntimeError, match="ci_ready"):
        run_certify_stage(cfg)


def test_run_certify_stage_ok(tmp_path: Path) -> None:
    out = tmp_path / "outputs"
    (out / "ack").mkdir(parents=True)
    (out / "ack" / "run_ack.json").write_text(
        json.dumps(
            {
                "status": "acknowledged",
                "ci_ready": True,
                "digest_aggregate_sha256": "c" * 64,
                "emit_manifest_path": "/e/emit.json",
                "output_root": str(out.resolve()),
            }
        ),
        encoding="utf-8",
    )
    cfg = {
        "paths": {"output_root": str(out)},
        "seed": 11,
        "experiment": {"tier": "tier0"},
        "ack": {},
        "certify": {},
    }
    result = run_certify_stage(cfg)
    assert result["status"] == "certified"
    data = json.loads(Path(result["manifest_path"]).read_text(encoding="utf-8"))
    assert data["status"] == "certified"
