import json
from pathlib import Path

import pytest

from defectslerp.orchestration.attest_stage import resolve_attest_root, run_attest_stage
from defectslerp.orchestration.pin_stage import run_pin_stage


def test_resolve_attest_root(tmp_path: Path) -> None:
    cfg = {"paths": {"output_root": str(tmp_path / "out")}, "attest": {}}
    assert resolve_attest_root(cfg) == tmp_path / "out" / "attest"


def test_run_attest_stage_dry_run(tmp_path: Path) -> None:
    cfg = {"paths": {"output_root": str(tmp_path / "out")}, "attest": {"dry_run": True}}
    result = run_attest_stage(cfg)
    assert result["dry_run"] is True
    assert "manifest_path" in result
    assert "pin_manifest_path" in result


def test_run_attest_stage_missing_pin_raises(tmp_path: Path) -> None:
    out = tmp_path / "outputs"
    out.mkdir(parents=True)
    cfg = {"paths": {"output_root": str(out)}, "attest": {}}
    with pytest.raises(FileNotFoundError, match="pin"):
        run_attest_stage(cfg)


def test_run_attest_stage_bad_pin_status_raises(tmp_path: Path) -> None:
    out = tmp_path / "outputs"
    pin_d = out / "pin"
    pin_d.mkdir(parents=True)
    (pin_d / "run_pin.json").write_text(json.dumps({"status": "draft"}), encoding="utf-8")
    cfg = {"paths": {"output_root": str(out)}, "attest": {}}
    with pytest.raises(RuntimeError, match="status"):
        run_attest_stage(cfg)


def test_run_attest_stage_mismatch_after_tamper_raises(tmp_path: Path) -> None:
    out = tmp_path / "outputs"
    reg = out / "register"
    reg.mkdir(parents=True)
    (reg / "run_register.json").write_text(json.dumps({"line_appended": True}), encoding="utf-8")
    (reg / "certified_runs.jsonl").write_text("{}\n", encoding="utf-8")
    cfg_base = {"paths": {"output_root": str(out)}, "pin": {}, "attest": {}}
    run_pin_stage(cfg_base)
    p = reg / "certified_runs.jsonl"
    p.write_text(p.read_text(encoding="utf-8") + '{"tamper":true}\n', encoding="utf-8")
    with pytest.raises(RuntimeError, match="changed since pin|mismatch"):
        run_attest_stage(cfg_base)


def test_run_attest_stage_ok(tmp_path: Path) -> None:
    out = tmp_path / "outputs"
    reg = out / "register"
    reg.mkdir(parents=True)
    (reg / "run_register.json").write_text(json.dumps({"line_appended": True}), encoding="utf-8")
    (reg / "certified_runs.jsonl").write_text('{"ok": true}\n', encoding="utf-8")
    cfg = {"paths": {"output_root": str(out)}, "pin": {}, "attest": {}}
    run_pin_stage(cfg)
    result = run_attest_stage(cfg)
    assert result["dry_run"] is False
    assert result["status"] == "attested"
    man = json.loads(Path(result["manifest_path"]).read_text(encoding="utf-8"))
    assert man["status"] == "attested"
    assert len(man.get("pin_aggregate_sha256", "")) == 64
