import json
from pathlib import Path

import pytest

from defectslerp.orchestration.pin_stage import resolve_pin_root, run_pin_stage


def test_resolve_pin_root(tmp_path: Path) -> None:
    cfg = {"paths": {"output_root": str(tmp_path / "out")}, "pin": {}}
    assert resolve_pin_root(cfg) == tmp_path / "out" / "pin"


def test_run_pin_stage_dry_run(tmp_path: Path) -> None:
    cfg = {"paths": {"output_root": str(tmp_path / "out")}, "pin": {"dry_run": True}}
    result = run_pin_stage(cfg)
    assert result["dry_run"] is True
    assert "manifest_path" in result
    assert "targets" in result
    assert "register_manifest" in result["targets"]


def test_run_pin_stage_missing_register_manifest_raises(tmp_path: Path) -> None:
    out = tmp_path / "outputs"
    out.mkdir(parents=True)
    cfg = {"paths": {"output_root": str(out)}, "pin": {}}
    with pytest.raises(FileNotFoundError, match="register"):
        run_pin_stage(cfg)


def test_run_pin_stage_missing_line_appended_raises(tmp_path: Path) -> None:
    out = tmp_path / "outputs"
    reg = out / "register"
    reg.mkdir(parents=True)
    (reg / "run_register.json").write_text(json.dumps({"line_appended": False}), encoding="utf-8")
    (reg / "certified_runs.jsonl").write_text("{}\n", encoding="utf-8")
    cfg = {"paths": {"output_root": str(out)}, "pin": {}}
    with pytest.raises(RuntimeError, match="line_appended"):
        run_pin_stage(cfg)


def test_run_pin_stage_empty_jsonl_raises(tmp_path: Path) -> None:
    out = tmp_path / "outputs"
    reg = out / "register"
    reg.mkdir(parents=True)
    (reg / "run_register.json").write_text(json.dumps({"line_appended": True}), encoding="utf-8")
    (reg / "certified_runs.jsonl").write_text("", encoding="utf-8")
    cfg = {"paths": {"output_root": str(out)}, "pin": {}}
    with pytest.raises(RuntimeError, match="empty"):
        run_pin_stage(cfg)


def test_run_pin_stage_ok(tmp_path: Path) -> None:
    out = tmp_path / "outputs"
    reg = out / "register"
    reg.mkdir(parents=True)
    (reg / "run_register.json").write_text(json.dumps({"line_appended": True}), encoding="utf-8")
    (reg / "certified_runs.jsonl").write_text('{"ok": true}\n', encoding="utf-8")
    cfg = {"paths": {"output_root": str(out)}, "pin": {}}
    result = run_pin_stage(cfg)
    assert result["dry_run"] is False
    assert result["status"] == "pinned"
    man = json.loads(Path(result["manifest_path"]).read_text(encoding="utf-8"))
    assert man["status"] == "pinned"
    assert len(man["aggregate_sha256"]) == 64
    assert man["files"]["register_manifest"]["present"] is True
    assert man["files"]["register_jsonl"]["present"] is True
