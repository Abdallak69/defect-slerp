import json
from pathlib import Path

import pytest

from defectslerp.orchestration.attest_stage import run_attest_stage
from defectslerp.orchestration.enroll_stage import resolve_enroll_root, run_enroll_stage
from defectslerp.orchestration.pin_stage import run_pin_stage
from defectslerp.orchestration.ratify_stage import run_ratify_stage
from defectslerp.orchestration.relay_stage import run_relay_stage
from defectslerp.orchestration.vouch_stage import run_vouch_stage


def test_resolve_enroll_root(tmp_path: Path) -> None:
    cfg = {"paths": {"output_root": str(tmp_path / "out")}, "enroll": {}}
    assert resolve_enroll_root(cfg) == tmp_path / "out" / "enroll"


def test_run_enroll_stage_dry_run(tmp_path: Path) -> None:
    cfg = {"paths": {"output_root": str(tmp_path / "out")}, "enroll": {"dry_run": True}}
    result = run_enroll_stage(cfg)
    assert result["dry_run"] is True
    assert "jsonl_path" in result
    assert "ratify_manifest_path" in result


def test_run_enroll_stage_missing_ratify_raises(tmp_path: Path) -> None:
    out = tmp_path / "outputs"
    out.mkdir(parents=True)
    cfg = {"paths": {"output_root": str(out)}, "enroll": {}}
    with pytest.raises(FileNotFoundError, match="ratify"):
        run_enroll_stage(cfg)


def test_run_enroll_stage_bad_ratify_status_raises(tmp_path: Path) -> None:
    out = tmp_path / "outputs"
    rd = out / "ratify"
    rd.mkdir(parents=True)
    (rd / "run_ratify.json").write_text(
        json.dumps({"status": "pending", "register_ci_ready": True}),
        encoding="utf-8",
    )
    cfg = {"paths": {"output_root": str(out)}, "ratify": {}, "enroll": {}}
    with pytest.raises(RuntimeError, match="status"):
        run_enroll_stage(cfg)


def test_run_enroll_stage_ok(tmp_path: Path) -> None:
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
    }
    run_pin_stage(cfg)
    run_attest_stage(cfg)
    run_relay_stage(cfg)
    run_vouch_stage(cfg)
    run_ratify_stage(cfg)
    result = run_enroll_stage(cfg)
    assert result["dry_run"] is False
    jl = Path(result["jsonl_path"])
    assert jl.is_file()
    line = jl.read_text(encoding="utf-8").strip()
    row = json.loads(line)
    assert row["config_seed"] == 7
    man = json.loads(Path(result["manifest_path"]).read_text(encoding="utf-8"))
    assert man["line_appended"] is True
