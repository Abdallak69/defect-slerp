import json
from pathlib import Path

import pytest

from defectslerp.orchestration.attest_stage import run_attest_stage
from defectslerp.orchestration.dock_stage import resolve_dock_root, run_dock_stage
from defectslerp.orchestration.enroll_stage import run_enroll_stage
from defectslerp.orchestration.moor_stage import run_moor_stage
from defectslerp.orchestration.pin_stage import run_pin_stage
from defectslerp.orchestration.ratify_stage import run_ratify_stage
from defectslerp.orchestration.relay_stage import run_relay_stage
from defectslerp.orchestration.vouch_stage import run_vouch_stage


def test_resolve_dock_root(tmp_path: Path) -> None:
    cfg = {"paths": {"output_root": str(tmp_path / "out")}, "dock": {}}
    assert resolve_dock_root(cfg) == tmp_path / "out" / "dock"


def test_run_dock_stage_dry_run(tmp_path: Path) -> None:
    cfg = {"paths": {"output_root": str(tmp_path / "out")}, "dock": {"dry_run": True}}
    result = run_dock_stage(cfg)
    assert result["dry_run"] is True
    assert "manifest_path" in result
    assert "moor_manifest_path" in result


def test_run_dock_stage_missing_moor_raises(tmp_path: Path) -> None:
    out = tmp_path / "outputs"
    out.mkdir(parents=True)
    cfg = {"paths": {"output_root": str(out)}, "dock": {}}
    with pytest.raises(FileNotFoundError, match="moor"):
        run_dock_stage(cfg)


def test_run_dock_stage_bad_moor_status_raises(tmp_path: Path) -> None:
    out = tmp_path / "outputs"
    md = out / "moor"
    md.mkdir(parents=True)
    (md / "run_moor.json").write_text(json.dumps({"status": "draft"}), encoding="utf-8")
    cfg = {"paths": {"output_root": str(out)}, "moor": {}, "dock": {}}
    with pytest.raises(RuntimeError, match="status"):
        run_dock_stage(cfg)


def test_run_dock_stage_tamper_raises(tmp_path: Path) -> None:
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
    }
    run_pin_stage(cfg)
    run_attest_stage(cfg)
    run_relay_stage(cfg)
    run_vouch_stage(cfg)
    run_ratify_stage(cfg)
    run_enroll_stage(cfg)
    run_moor_stage(cfg)
    jl = out / "enroll" / "ratified_tail_runs.jsonl"
    jl.write_text(jl.read_text(encoding="utf-8") + '{"x":1}\n', encoding="utf-8")
    with pytest.raises(RuntimeError, match="changed since moor|mismatch"):
        run_dock_stage(cfg)


def test_run_dock_stage_ok(tmp_path: Path) -> None:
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
    }
    run_pin_stage(cfg)
    run_attest_stage(cfg)
    run_relay_stage(cfg)
    run_vouch_stage(cfg)
    run_ratify_stage(cfg)
    run_enroll_stage(cfg)
    run_moor_stage(cfg)
    result = run_dock_stage(cfg)
    assert result["dry_run"] is False
    assert result["status"] == "docked"
    man = json.loads(Path(result["manifest_path"]).read_text(encoding="utf-8"))
    assert man["status"] == "docked"
    assert len(str(man.get("moor_aggregate_sha256", ""))) == 64
