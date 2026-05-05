import json
from pathlib import Path

import pytest

from defectslerp.orchestration.attest_stage import run_attest_stage
from defectslerp.orchestration.belay_stage import run_belay_stage
from defectslerp.orchestration.buoy_stage import run_buoy_stage
from defectslerp.orchestration.cleat_stage import run_cleat_stage
from defectslerp.orchestration.dock_stage import run_dock_stage
from defectslerp.orchestration.enroll_stage import run_enroll_stage
from defectslerp.orchestration.haul_stage import resolve_haul_root, run_haul_stage
from defectslerp.orchestration.moor_stage import run_moor_stage
from defectslerp.orchestration.pin_stage import run_pin_stage
from defectslerp.orchestration.ratify_stage import run_ratify_stage
from defectslerp.orchestration.relay_stage import run_relay_stage
from defectslerp.orchestration.vouch_stage import run_vouch_stage
from defectslerp.orchestration.warp_stage import run_warp_stage


def test_resolve_haul_root(tmp_path: Path) -> None:
    cfg = {"paths": {"output_root": str(tmp_path / "out")}, "haul": {}}
    assert resolve_haul_root(cfg) == tmp_path / "out" / "haul"


def test_run_haul_stage_dry_run(tmp_path: Path) -> None:
    cfg = {"paths": {"output_root": str(tmp_path / "out")}, "haul": {"dry_run": True}}
    result = run_haul_stage(cfg)
    assert result["dry_run"] is True
    assert "manifest_path" in result
    assert "targets" in result


def test_run_haul_stage_missing_warp_manifest_raises(tmp_path: Path) -> None:
    out = tmp_path / "outputs"
    out.mkdir(parents=True)
    cfg = {"paths": {"output_root": str(out)}, "haul": {}}
    with pytest.raises(FileNotFoundError, match="warp"):
        run_haul_stage(cfg)


def test_run_haul_stage_missing_line_appended_raises(tmp_path: Path) -> None:
    out = tmp_path / "outputs"
    wd = out / "warp"
    wd.mkdir(parents=True)
    (wd / "run_warp.json").write_text(json.dumps({"line_appended": False}), encoding="utf-8")
    (wd / "belayed_tail_runs.jsonl").write_text("{}\n", encoding="utf-8")
    cfg = {"paths": {"output_root": str(out)}, "warp": {}, "haul": {}}
    with pytest.raises(RuntimeError, match="line_appended"):
        run_haul_stage(cfg)


def test_run_haul_stage_empty_jsonl_raises(tmp_path: Path) -> None:
    out = tmp_path / "outputs"
    wd = out / "warp"
    wd.mkdir(parents=True)
    (wd / "run_warp.json").write_text(json.dumps({"line_appended": True}), encoding="utf-8")
    (wd / "belayed_tail_runs.jsonl").write_text("", encoding="utf-8")
    cfg = {"paths": {"output_root": str(out)}, "warp": {}, "haul": {}}
    with pytest.raises(RuntimeError, match="empty"):
        run_haul_stage(cfg)


def test_run_haul_stage_ok(tmp_path: Path) -> None:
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
        "cleat": {},
        "belay": {},
        "warp": {},
        "haul": {},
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
    run_cleat_stage(cfg)
    run_belay_stage(cfg)
    run_warp_stage(cfg)
    result = run_haul_stage(cfg)
    assert result["dry_run"] is False
    assert result["status"] == "hauled"
    man = json.loads(Path(result["manifest_path"]).read_text(encoding="utf-8"))
    assert man["status"] == "hauled"
    assert len(man["aggregate_sha256"]) == 64
