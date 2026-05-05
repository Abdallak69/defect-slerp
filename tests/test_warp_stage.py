import json
from pathlib import Path

import pytest

from defectslerp.orchestration.attest_stage import run_attest_stage
from defectslerp.orchestration.belay_stage import run_belay_stage
from defectslerp.orchestration.buoy_stage import run_buoy_stage
from defectslerp.orchestration.cleat_stage import run_cleat_stage
from defectslerp.orchestration.dock_stage import run_dock_stage
from defectslerp.orchestration.enroll_stage import run_enroll_stage
from defectslerp.orchestration.moor_stage import run_moor_stage
from defectslerp.orchestration.pin_stage import run_pin_stage
from defectslerp.orchestration.ratify_stage import run_ratify_stage
from defectslerp.orchestration.relay_stage import run_relay_stage
from defectslerp.orchestration.vouch_stage import run_vouch_stage
from defectslerp.orchestration.warp_stage import resolve_warp_root, run_warp_stage


def test_resolve_warp_root(tmp_path: Path) -> None:
    cfg = {"paths": {"output_root": str(tmp_path / "out")}, "warp": {}}
    assert resolve_warp_root(cfg) == tmp_path / "out" / "warp"


def test_run_warp_stage_dry_run(tmp_path: Path) -> None:
    cfg = {"paths": {"output_root": str(tmp_path / "out")}, "warp": {"dry_run": True}}
    result = run_warp_stage(cfg)
    assert result["dry_run"] is True
    assert "jsonl_path" in result
    assert "belay_manifest_path" in result


def test_run_warp_stage_missing_belay_raises(tmp_path: Path) -> None:
    out = tmp_path / "outputs"
    out.mkdir(parents=True)
    cfg = {"paths": {"output_root": str(out)}, "warp": {}}
    with pytest.raises(FileNotFoundError, match="belay"):
        run_warp_stage(cfg)


def test_run_warp_stage_bad_belay_status_raises(tmp_path: Path) -> None:
    out = tmp_path / "outputs"
    bd = out / "belay"
    bd.mkdir(parents=True)
    (bd / "run_belay.json").write_text(
        json.dumps({"status": "pending", "enroll_tail_ci_ready": True}),
        encoding="utf-8",
    )
    cfg = {"paths": {"output_root": str(out)}, "belay": {}, "warp": {}}
    with pytest.raises(RuntimeError, match="status"):
        run_warp_stage(cfg)


def test_run_warp_stage_not_enroll_tail_ci_ready_raises(tmp_path: Path) -> None:
    out = tmp_path / "outputs"
    bd = out / "belay"
    bd.mkdir(parents=True)
    (bd / "run_belay.json").write_text(
        json.dumps({"status": "belayed", "enroll_tail_ci_ready": False}),
        encoding="utf-8",
    )
    cfg = {"paths": {"output_root": str(out)}, "belay": {}, "warp": {}}
    with pytest.raises(RuntimeError, match="enroll_tail_ci_ready"):
        run_warp_stage(cfg)


def test_run_warp_stage_ok(tmp_path: Path) -> None:
    out = tmp_path / "outputs"
    reg = out / "register"
    reg.mkdir(parents=True)
    (reg / "run_register.json").write_text(json.dumps({"line_appended": True}), encoding="utf-8")
    (reg / "certified_runs.jsonl").write_text("{}\n", encoding="utf-8")
    cfg = {
        "paths": {"output_root": str(out)},
        "seed": 7,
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
        "belay": {},
        "warp": {},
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
    result = run_warp_stage(cfg)
    assert result["dry_run"] is False
    jl = Path(result["jsonl_path"])
    assert jl.is_file()
    line = jl.read_text(encoding="utf-8").strip().split("\n")[-1]
    row = json.loads(line)
    assert row["config_seed"] == 7
    man = json.loads(Path(result["manifest_path"]).read_text(encoding="utf-8"))
    assert man["line_appended"] is True
