import json
from pathlib import Path

import pytest

from defectslerp.orchestration.attest_stage import run_attest_stage
from defectslerp.orchestration.pin_stage import run_pin_stage
from defectslerp.orchestration.relay_stage import resolve_relay_root, run_relay_stage


def test_resolve_relay_root(tmp_path: Path) -> None:
    cfg = {"paths": {"output_root": str(tmp_path / "out")}, "relay": {}}
    assert resolve_relay_root(cfg) == tmp_path / "out" / "relay"


def test_run_relay_stage_dry_run(tmp_path: Path) -> None:
    cfg = {"paths": {"output_root": str(tmp_path / "out")}, "relay": {"dry_run": True}}
    result = run_relay_stage(cfg)
    assert result["dry_run"] is True
    assert "manifest_path" in result
    assert "attest_manifest_path" in result


def test_run_relay_stage_missing_attest_raises(tmp_path: Path) -> None:
    out = tmp_path / "outputs"
    out.mkdir(parents=True)
    cfg = {"paths": {"output_root": str(out)}, "relay": {}}
    with pytest.raises(FileNotFoundError, match="attest"):
        run_relay_stage(cfg)


def test_run_relay_stage_bad_attest_status_raises(tmp_path: Path) -> None:
    out = tmp_path / "outputs"
    ad = out / "attest"
    ad.mkdir(parents=True)
    (ad / "run_attest.json").write_text(json.dumps({"status": "pending"}), encoding="utf-8")
    cfg = {"paths": {"output_root": str(out)}, "attest": {}, "relay": {}}
    with pytest.raises(RuntimeError, match="status"):
        run_relay_stage(cfg)


def test_run_relay_stage_ok(tmp_path: Path) -> None:
    out = tmp_path / "outputs"
    reg = out / "register"
    reg.mkdir(parents=True)
    (reg / "run_register.json").write_text(json.dumps({"line_appended": True}), encoding="utf-8")
    (reg / "certified_runs.jsonl").write_text("{}\n", encoding="utf-8")
    cfg = {"paths": {"output_root": str(out)}, "pin": {}, "attest": {}, "relay": {}}
    run_pin_stage(cfg)
    run_attest_stage(cfg)
    result = run_relay_stage(cfg)
    assert result["dry_run"] is False
    assert result["status"] == "relayed"
    assert result["register_ci_ready"] is True
    man = json.loads(Path(result["manifest_path"]).read_text(encoding="utf-8"))
    assert man["status"] == "relayed"
    assert man["register_ci_ready"] is True
    assert len(str(man.get("pin_aggregate_sha256", ""))) == 64
