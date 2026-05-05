import json
from pathlib import Path

import pytest

from defectslerp.orchestration.attest_stage import run_attest_stage
from defectslerp.orchestration.belay_stage import resolve_belay_root, run_belay_stage
from defectslerp.orchestration.buoy_stage import run_buoy_stage
from defectslerp.orchestration.cleat_stage import run_cleat_stage
from defectslerp.orchestration.dock_stage import run_dock_stage
from defectslerp.orchestration.enroll_stage import run_enroll_stage
from defectslerp.orchestration.moor_stage import run_moor_stage
from defectslerp.orchestration.pin_stage import run_pin_stage
from defectslerp.orchestration.ratify_stage import run_ratify_stage
from defectslerp.orchestration.relay_stage import run_relay_stage
from defectslerp.orchestration.vouch_stage import run_vouch_stage


def test_resolve_belay_root(tmp_path: Path) -> None:
    cfg = {"paths": {"output_root": str(tmp_path / "out")}, "belay": {}}
    assert resolve_belay_root(cfg) == tmp_path / "out" / "belay"


def test_run_belay_stage_dry_run(tmp_path: Path) -> None:
    cfg = {"paths": {"output_root": str(tmp_path / "out")}, "belay": {"dry_run": True}}
    result = run_belay_stage(cfg)
    assert result["dry_run"] is True
    assert "manifest_path" in result
    assert "cleat_manifest_path" in result


def test_run_belay_stage_missing_cleat_raises(tmp_path: Path) -> None:
    out = tmp_path / "outputs"
    out.mkdir(parents=True)
    cfg = {"paths": {"output_root": str(out)}, "belay": {}}
    with pytest.raises(FileNotFoundError, match="cleat"):
        run_belay_stage(cfg)


def test_run_belay_stage_bad_cleat_status_raises(tmp_path: Path) -> None:
    out = tmp_path / "outputs"
    cd = out / "cleat"
    cd.mkdir(parents=True)
    (cd / "run_cleat.json").write_text(
        json.dumps({"status": "pending", "enroll_tail_ci_ready": True}),
        encoding="utf-8",
    )
    cfg = {"paths": {"output_root": str(out)}, "cleat": {}, "belay": {}}
    with pytest.raises(RuntimeError, match="status"):
        run_belay_stage(cfg)


def test_run_belay_stage_not_enroll_tail_ci_ready_raises(tmp_path: Path) -> None:
    out = tmp_path / "outputs"
    cd = out / "cleat"
    cd.mkdir(parents=True)
    (cd / "run_cleat.json").write_text(
        json.dumps({"status": "cleated", "enroll_tail_ci_ready": False}),
        encoding="utf-8",
    )
    cfg = {"paths": {"output_root": str(out)}, "cleat": {}, "belay": {}}
    with pytest.raises(RuntimeError, match="enroll_tail_ci_ready"):
        run_belay_stage(cfg)


def test_run_belay_stage_ok(tmp_path: Path) -> None:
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
        "belay": {},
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
    result = run_belay_stage(cfg)
    assert result["dry_run"] is False
    assert result["status"] == "belayed"
    data = json.loads(Path(result["manifest_path"]).read_text(encoding="utf-8"))
    assert data["status"] == "belayed"
    assert data["enroll_tail_ci_ready"] is True
