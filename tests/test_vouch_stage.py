import json
from pathlib import Path

import pytest

from defectslerp.orchestration.attest_stage import run_attest_stage
from defectslerp.orchestration.pin_stage import run_pin_stage
from defectslerp.orchestration.relay_stage import run_relay_stage
from defectslerp.orchestration.vouch_stage import resolve_vouch_root, run_vouch_stage


def test_resolve_vouch_root(tmp_path: Path) -> None:
    cfg = {"paths": {"output_root": str(tmp_path / "out")}, "vouch": {}}
    assert resolve_vouch_root(cfg) == tmp_path / "out" / "vouch"


def test_run_vouch_stage_dry_run(tmp_path: Path) -> None:
    cfg = {"paths": {"output_root": str(tmp_path / "out")}, "vouch": {"dry_run": True}}
    result = run_vouch_stage(cfg)
    assert result["dry_run"] is True
    assert "manifest_path" in result
    assert "relay_manifest_path" in result


def test_run_vouch_stage_missing_relay_raises(tmp_path: Path) -> None:
    out = tmp_path / "outputs"
    out.mkdir(parents=True)
    cfg = {"paths": {"output_root": str(out)}, "vouch": {}}
    with pytest.raises(FileNotFoundError, match="relay"):
        run_vouch_stage(cfg)


def test_run_vouch_stage_bad_relay_status_raises(tmp_path: Path) -> None:
    out = tmp_path / "outputs"
    rd = out / "relay"
    rd.mkdir(parents=True)
    (rd / "run_relay.json").write_text(json.dumps({"status": "pending"}), encoding="utf-8")
    cfg = {"paths": {"output_root": str(out)}, "relay": {}, "vouch": {}}
    with pytest.raises(RuntimeError, match="status"):
        run_vouch_stage(cfg)


def test_run_vouch_stage_missing_register_ci_ready_raises(tmp_path: Path) -> None:
    out = tmp_path / "outputs"
    rd = out / "relay"
    rd.mkdir(parents=True)
    (rd / "run_relay.json").write_text(
        json.dumps({"status": "relayed", "register_ci_ready": False}),
        encoding="utf-8",
    )
    cfg = {"paths": {"output_root": str(out)}, "relay": {}, "vouch": {}}
    with pytest.raises(RuntimeError, match="register_ci_ready"):
        run_vouch_stage(cfg)


def test_run_vouch_stage_ok(tmp_path: Path) -> None:
    out = tmp_path / "outputs"
    reg = out / "register"
    reg.mkdir(parents=True)
    (reg / "run_register.json").write_text(json.dumps({"line_appended": True}), encoding="utf-8")
    (reg / "certified_runs.jsonl").write_text("{}\n", encoding="utf-8")
    cfg = {"paths": {"output_root": str(out)}, "pin": {}, "attest": {}, "relay": {}, "vouch": {}}
    run_pin_stage(cfg)
    run_attest_stage(cfg)
    run_relay_stage(cfg)
    result = run_vouch_stage(cfg)
    assert result["dry_run"] is False
    assert result["status"] == "vouched"
    man = json.loads(Path(result["manifest_path"]).read_text(encoding="utf-8"))
    assert man["status"] == "vouched"
    assert man["register_ci_ready"] is True
