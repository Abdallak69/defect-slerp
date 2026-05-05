import json
from pathlib import Path

import pytest

from defectslerp.orchestration.attest_stage import run_attest_stage
from defectslerp.orchestration.buoy_stage import resolve_buoy_root, run_buoy_stage
from defectslerp.orchestration.dock_stage import run_dock_stage
from defectslerp.orchestration.enroll_stage import run_enroll_stage
from defectslerp.orchestration.moor_stage import run_moor_stage
from defectslerp.orchestration.pin_stage import run_pin_stage
from defectslerp.orchestration.ratify_stage import run_ratify_stage
from defectslerp.orchestration.relay_stage import run_relay_stage
from defectslerp.orchestration.vouch_stage import run_vouch_stage


def test_resolve_buoy_root(tmp_path: Path) -> None:
    cfg = {"paths": {"output_root": str(tmp_path / "out")}, "buoy": {}}
    assert resolve_buoy_root(cfg) == tmp_path / "out" / "buoy"


def test_run_buoy_stage_dry_run(tmp_path: Path) -> None:
    cfg = {"paths": {"output_root": str(tmp_path / "out")}, "buoy": {"dry_run": True}}
    result = run_buoy_stage(cfg)
    assert result["dry_run"] is True
    assert "manifest_path" in result
    assert "dock_manifest_path" in result


def test_run_buoy_stage_missing_dock_raises(tmp_path: Path) -> None:
    out = tmp_path / "outputs"
    out.mkdir(parents=True)
    cfg = {"paths": {"output_root": str(out)}, "buoy": {}}
    with pytest.raises(FileNotFoundError, match="dock"):
        run_buoy_stage(cfg)


def test_run_buoy_stage_bad_dock_status_raises(tmp_path: Path) -> None:
    out = tmp_path / "outputs"
    dd = out / "dock"
    dd.mkdir(parents=True)
    (dd / "run_dock.json").write_text(json.dumps({"status": "pending"}), encoding="utf-8")
    cfg = {"paths": {"output_root": str(out)}, "dock": {}, "buoy": {}}
    with pytest.raises(RuntimeError, match="status"):
        run_buoy_stage(cfg)


def test_run_buoy_stage_ok(tmp_path: Path) -> None:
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
        "enroll": {},
        "moor": {},
        "dock": {},
        "buoy": {},
    }
    run_pin_stage(cfg)
    run_attest_stage(cfg)
    run_relay_stage(cfg)
    run_vouch_stage(cfg)
    run_ratify_stage(cfg)
    run_enroll_stage(cfg)
    run_moor_stage(cfg)
    run_dock_stage(cfg)
    result = run_buoy_stage(cfg)
    assert result["dry_run"] is False
    assert result["status"] == "buoyed"
    assert result["enroll_tail_ci_ready"] is True
    man = json.loads(Path(result["manifest_path"]).read_text(encoding="utf-8"))
    assert man["status"] == "buoyed"
    assert man["enroll_tail_ci_ready"] is True
