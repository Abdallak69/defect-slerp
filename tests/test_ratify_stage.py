import json
from pathlib import Path

import pytest

from defectslerp.orchestration.attest_stage import run_attest_stage
from defectslerp.orchestration.pin_stage import run_pin_stage
from defectslerp.orchestration.ratify_stage import resolve_ratify_root, run_ratify_stage
from defectslerp.orchestration.relay_stage import run_relay_stage
from defectslerp.orchestration.vouch_stage import run_vouch_stage


def test_resolve_ratify_root(tmp_path: Path) -> None:
    cfg = {"paths": {"output_root": str(tmp_path / "out")}, "ratify": {}}
    assert resolve_ratify_root(cfg) == tmp_path / "out" / "ratify"


def test_run_ratify_stage_dry_run(tmp_path: Path) -> None:
    cfg = {"paths": {"output_root": str(tmp_path / "out")}, "ratify": {"dry_run": True}}
    result = run_ratify_stage(cfg)
    assert result["dry_run"] is True
    assert "manifest_path" in result
    assert "vouch_manifest_path" in result


def test_run_ratify_stage_missing_vouch_raises(tmp_path: Path) -> None:
    out = tmp_path / "outputs"
    out.mkdir(parents=True)
    cfg = {"paths": {"output_root": str(out)}, "ratify": {}}
    with pytest.raises(FileNotFoundError, match="vouch"):
        run_ratify_stage(cfg)


def test_run_ratify_stage_bad_vouch_status_raises(tmp_path: Path) -> None:
    out = tmp_path / "outputs"
    vd = out / "vouch"
    vd.mkdir(parents=True)
    (vd / "run_vouch.json").write_text(
        json.dumps({"status": "pending", "register_ci_ready": True}),
        encoding="utf-8",
    )
    cfg = {"paths": {"output_root": str(out)}, "vouch": {}, "ratify": {}}
    with pytest.raises(RuntimeError, match="status"):
        run_ratify_stage(cfg)


def test_run_ratify_stage_not_register_ci_ready_raises(tmp_path: Path) -> None:
    out = tmp_path / "outputs"
    vd = out / "vouch"
    vd.mkdir(parents=True)
    (vd / "run_vouch.json").write_text(
        json.dumps({"status": "vouched", "register_ci_ready": False}),
        encoding="utf-8",
    )
    cfg = {"paths": {"output_root": str(out)}, "vouch": {}, "ratify": {}}
    with pytest.raises(RuntimeError, match="register_ci_ready"):
        run_ratify_stage(cfg)


def test_run_ratify_stage_ok(tmp_path: Path) -> None:
    out = tmp_path / "outputs"
    reg = out / "register"
    reg.mkdir(parents=True)
    (reg / "run_register.json").write_text(json.dumps({"line_appended": True}), encoding="utf-8")
    (reg / "certified_runs.jsonl").write_text("{}\n", encoding="utf-8")
    cfg = {
        "paths": {"output_root": str(out)},
        "pin": {},
        "attest": {},
        "relay": {},
        "vouch": {},
        "ratify": {},
    }
    run_pin_stage(cfg)
    run_attest_stage(cfg)
    run_relay_stage(cfg)
    run_vouch_stage(cfg)
    result = run_ratify_stage(cfg)
    assert result["dry_run"] is False
    assert result["status"] == "ratified"
    data = json.loads(Path(result["manifest_path"]).read_text(encoding="utf-8"))
    assert data["status"] == "ratified"
    assert data["register_ci_ready"] is True
