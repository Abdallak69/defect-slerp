import json
from pathlib import Path

import pytest

from defectslerp.orchestration.attest_stage import run_attest_stage
from defectslerp.orchestration.belay_stage import run_belay_stage
from defectslerp.orchestration.buoy_stage import run_buoy_stage
from defectslerp.orchestration.cleat_stage import run_cleat_stage
from defectslerp.orchestration.dock_stage import run_dock_stage
from defectslerp.orchestration.enroll_stage import run_enroll_stage
from defectslerp.orchestration.haul_stage import run_haul_stage
from defectslerp.orchestration.moor_stage import run_moor_stage
from defectslerp.orchestration.pin_stage import run_pin_stage
from defectslerp.orchestration.ratify_stage import run_ratify_stage
from defectslerp.orchestration.reeve_stage import resolve_reeve_root, run_reeve_stage
from defectslerp.orchestration.relay_stage import run_relay_stage
from defectslerp.orchestration.vouch_stage import run_vouch_stage
from defectslerp.orchestration.warp_stage import run_warp_stage


def test_resolve_reeve_root(tmp_path: Path) -> None:
    cfg = {"paths": {"output_root": str(tmp_path / "out")}, "reeve": {}}
    assert resolve_reeve_root(cfg) == tmp_path / "out" / "reeve"


def test_run_reeve_stage_dry_run(tmp_path: Path) -> None:
    cfg = {"paths": {"output_root": str(tmp_path / "out")}, "reeve": {"dry_run": True}}
    result = run_reeve_stage(cfg)
    assert result["dry_run"] is True
    assert "manifest_path" in result
    assert "haul_manifest_path" in result


def test_run_reeve_stage_missing_haul_raises(tmp_path: Path) -> None:
    out = tmp_path / "outputs"
    out.mkdir(parents=True)
    cfg = {"paths": {"output_root": str(out)}, "reeve": {}}
    with pytest.raises(FileNotFoundError, match="haul"):
        run_reeve_stage(cfg)


def test_run_reeve_stage_bad_haul_status_raises(tmp_path: Path) -> None:
    out = tmp_path / "outputs"
    hd = out / "haul"
    hd.mkdir(parents=True)
    (hd / "run_haul.json").write_text(json.dumps({"status": "draft"}), encoding="utf-8")
    cfg = {"paths": {"output_root": str(out)}, "haul": {}, "reeve": {}}
    with pytest.raises(RuntimeError, match="status"):
        run_reeve_stage(cfg)


def test_run_reeve_stage_tamper_raises(tmp_path: Path) -> None:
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
        "reeve": {},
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
    run_haul_stage(cfg)
    jl = out / "warp" / "belayed_tail_runs.jsonl"
    jl.write_text(jl.read_text(encoding="utf-8") + '{"x":1}\n', encoding="utf-8")
    with pytest.raises(RuntimeError, match="changed since haul|mismatch"):
        run_reeve_stage(cfg)


def test_run_reeve_stage_ok(tmp_path: Path) -> None:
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
        "reeve": {},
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
    run_haul_stage(cfg)
    result = run_reeve_stage(cfg)
    assert result["dry_run"] is False
    assert result["status"] == "reeved"
    man = json.loads(Path(result["manifest_path"]).read_text(encoding="utf-8"))
    assert man["status"] == "reeved"
    assert len(str(man.get("haul_aggregate_sha256", ""))) == 64
