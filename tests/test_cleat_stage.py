import json
from pathlib import Path

import pytest

from defectslerp.orchestration.attest_stage import run_attest_stage
from defectslerp.orchestration.buoy_stage import run_buoy_stage
from defectslerp.orchestration.cleat_stage import resolve_cleat_root, run_cleat_stage
from defectslerp.orchestration.dock_stage import run_dock_stage
from defectslerp.orchestration.enroll_stage import run_enroll_stage
from defectslerp.orchestration.moor_stage import run_moor_stage
from defectslerp.orchestration.pin_stage import run_pin_stage
from defectslerp.orchestration.ratify_stage import run_ratify_stage
from defectslerp.orchestration.relay_stage import run_relay_stage
from defectslerp.orchestration.vouch_stage import run_vouch_stage


def test_resolve_cleat_root(tmp_path: Path) -> None:
    cfg = {"paths": {"output_root": str(tmp_path / "out")}, "cleat": {}}
    assert resolve_cleat_root(cfg) == tmp_path / "out" / "cleat"


def test_run_cleat_stage_dry_run(tmp_path: Path) -> None:
    cfg = {"paths": {"output_root": str(tmp_path / "out")}, "cleat": {"dry_run": True}}
    result = run_cleat_stage(cfg)
    assert result["dry_run"] is True
    assert "manifest_path" in result
    assert "buoy_manifest_path" in result


def test_run_cleat_stage_missing_buoy_raises(tmp_path: Path) -> None:
    out = tmp_path / "outputs"
    out.mkdir(parents=True)
    cfg = {"paths": {"output_root": str(out)}, "cleat": {}}
    with pytest.raises(FileNotFoundError, match="buoy"):
        run_cleat_stage(cfg)


def test_run_cleat_stage_bad_buoy_status_raises(tmp_path: Path) -> None:
    out = tmp_path / "outputs"
    bd = out / "buoy"
    bd.mkdir(parents=True)
    (bd / "run_buoy.json").write_text(json.dumps({"status": "pending"}), encoding="utf-8")
    cfg = {"paths": {"output_root": str(out)}, "buoy": {}, "cleat": {}}
    with pytest.raises(RuntimeError, match="status"):
        run_cleat_stage(cfg)


def test_run_cleat_stage_missing_enroll_tail_ci_ready_raises(tmp_path: Path) -> None:
    out = tmp_path / "outputs"
    bd = out / "buoy"
    bd.mkdir(parents=True)
    (bd / "run_buoy.json").write_text(
        json.dumps({"status": "buoyed", "enroll_tail_ci_ready": False}),
        encoding="utf-8",
    )
    cfg = {"paths": {"output_root": str(out)}, "buoy": {}, "cleat": {}}
    with pytest.raises(RuntimeError, match="enroll_tail_ci_ready"):
        run_cleat_stage(cfg)


def test_run_cleat_stage_ok(tmp_path: Path) -> None:
    out = tmp_path / "outputs"
    reg = out / "register"
    reg.mkdir(parents=True)
    (reg / "run_register.json").write_text(json.dumps({"line_appended": True}), encoding="utf-8")
    (reg / "certified_runs.jsonl").write_text("{}\n", encoding="utf-8")
    cfg = {
        "paths": {"output_root": str(out)},
        "seed": 42,
        "experiment": {"tier": "tier0"},
        "pin": {},
        "attest": {},
        "relay": {},
        "vouch": {},
        "ratify": {},
        "enroll": {},
        "moor": {},
        "dock": {},
        "buoy": {},
        "cleat": {},
    }
    run_pin_stage(cfg)
    run_attest_stage(cfg)
    run_relay_stage(cfg)
    run_vouch_stage(cfg)
    run_ratify_stage(cfg)
    run_enroll_stage(cfg)
    run_moor_stage(cfg)
    run_dock_stage(cfg)
    run_buoy_stage(cfg)
    result = run_cleat_stage(cfg)
    assert result["dry_run"] is False
    assert result["status"] == "cleated"
    man = json.loads(Path(result["manifest_path"]).read_text(encoding="utf-8"))
    assert man["status"] == "cleated"
    assert man["enroll_tail_ci_ready"] is True
