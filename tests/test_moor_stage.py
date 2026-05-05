import json
from pathlib import Path

import pytest

from defectslerp.orchestration.attest_stage import run_attest_stage
from defectslerp.orchestration.enroll_stage import run_enroll_stage
from defectslerp.orchestration.moor_stage import resolve_moor_root, run_moor_stage
from defectslerp.orchestration.pin_stage import run_pin_stage
from defectslerp.orchestration.ratify_stage import run_ratify_stage
from defectslerp.orchestration.relay_stage import run_relay_stage
from defectslerp.orchestration.vouch_stage import run_vouch_stage


def test_resolve_moor_root(tmp_path: Path) -> None:
    cfg = {"paths": {"output_root": str(tmp_path / "out")}, "moor": {}}
    assert resolve_moor_root(cfg) == tmp_path / "out" / "moor"


def test_run_moor_stage_dry_run(tmp_path: Path) -> None:
    cfg = {"paths": {"output_root": str(tmp_path / "out")}, "moor": {"dry_run": True}}
    result = run_moor_stage(cfg)
    assert result["dry_run"] is True
    assert "manifest_path" in result
    assert "targets" in result


def test_run_moor_stage_missing_enroll_manifest_raises(tmp_path: Path) -> None:
    out = tmp_path / "outputs"
    out.mkdir(parents=True)
    cfg = {"paths": {"output_root": str(out)}, "moor": {}}
    with pytest.raises(FileNotFoundError, match="enroll"):
        run_moor_stage(cfg)


def test_run_moor_stage_missing_line_appended_raises(tmp_path: Path) -> None:
    out = tmp_path / "outputs"
    ed = out / "enroll"
    ed.mkdir(parents=True)
    (ed / "run_enroll.json").write_text(json.dumps({"line_appended": False}), encoding="utf-8")
    (ed / "ratified_tail_runs.jsonl").write_text("{}\n", encoding="utf-8")
    cfg = {"paths": {"output_root": str(out)}, "enroll": {}, "moor": {}}
    with pytest.raises(RuntimeError, match="line_appended"):
        run_moor_stage(cfg)


def test_run_moor_stage_empty_jsonl_raises(tmp_path: Path) -> None:
    out = tmp_path / "outputs"
    ed = out / "enroll"
    ed.mkdir(parents=True)
    (ed / "run_enroll.json").write_text(json.dumps({"line_appended": True}), encoding="utf-8")
    (ed / "ratified_tail_runs.jsonl").write_text("", encoding="utf-8")
    cfg = {"paths": {"output_root": str(out)}, "enroll": {}, "moor": {}}
    with pytest.raises(RuntimeError, match="empty"):
        run_moor_stage(cfg)


def test_run_moor_stage_ok(tmp_path: Path) -> None:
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
    }
    run_pin_stage(cfg)
    run_attest_stage(cfg)
    run_relay_stage(cfg)
    run_vouch_stage(cfg)
    run_ratify_stage(cfg)
    run_enroll_stage(cfg)
    result = run_moor_stage(cfg)
    assert result["dry_run"] is False
    assert result["status"] == "moored"
    man = json.loads(Path(result["manifest_path"]).read_text(encoding="utf-8"))
    assert man["status"] == "moored"
    assert len(man["aggregate_sha256"]) == 64
