import json
from pathlib import Path

import pytest

from defectslerp.orchestration.gate_stage import resolve_gate_root, run_gate_stage


def test_resolve_gate_root(tmp_path: Path) -> None:
    cfg = {"paths": {"output_root": str(tmp_path / "out")}, "gate": {}}
    assert resolve_gate_root(cfg) == tmp_path / "out" / "gate"


def test_run_gate_stage_dry_run(tmp_path: Path) -> None:
    cfg = {"paths": {"output_root": str(tmp_path / "out")}, "export": {}, "gate": {"dry_run": True}}
    result = run_gate_stage(cfg)
    assert result["dry_run"] is True
    assert "gate_path" in result


def test_run_gate_stage_rejects_bad_export_subdir(tmp_path: Path) -> None:
    out = tmp_path / "outputs"
    out.mkdir(parents=True)
    cfg = {
        "paths": {"output_root": str(out)},
        "export": {"subdir": "../evil"},
        "gate": {},
    }
    with pytest.raises(ValueError, match="escapes"):
        run_gate_stage(cfg)


def test_run_gate_stage_writes_fail_without_strict(tmp_path: Path) -> None:
    out = tmp_path / "outputs"
    out.mkdir(parents=True)
    cfg = {"paths": {"output_root": str(out)}, "export": {}, "gate": {"strict": False}}
    result = run_gate_stage(cfg)
    assert result["pass"] is False
    assert result["n_failed"] >= 1
    data = json.loads(Path(result["gate_path"]).read_text(encoding="utf-8"))
    assert data["pass"] is False


def test_run_gate_stage_strict_raises(tmp_path: Path) -> None:
    out = tmp_path / "outputs"
    out.mkdir(parents=True)
    cfg = {"paths": {"output_root": str(out)}, "export": {}, "gate": {"strict": True}}
    with pytest.raises(RuntimeError, match="Gate failed"):
        run_gate_stage(cfg)


def _valid_seal_payload() -> dict:
    h = "a" * 64
    return {
        "bundle_sha256": h,
        "n_files": 1,
        "files": [{"relative_path": "x.txt", "sha256": h, "bytes": 1}],
    }


def test_run_gate_stage_passes_when_handoff_ready(tmp_path: Path) -> None:
    out = tmp_path / "outputs"
    handoff = out / "export" / "latest"
    handoff.mkdir(parents=True)
    (handoff / "export_manifest.json").write_text(json.dumps({"n_files": 1}), encoding="utf-8")
    seal_root = out / "seal"
    seal_root.mkdir(parents=True)
    (seal_root / "run_seal.json").write_text(json.dumps(_valid_seal_payload()), encoding="utf-8")

    cfg = {"paths": {"output_root": str(out)}, "export": {}, "seal": {}, "gate": {}}
    result = run_gate_stage(cfg)
    assert result["pass"] is True
    assert result["n_failed"] == 0


def test_run_gate_stage_require_verify_pass(tmp_path: Path) -> None:
    out = tmp_path / "outputs"
    handoff = out / "export" / "latest"
    handoff.mkdir(parents=True)
    (handoff / "export_manifest.json").write_text("{}", encoding="utf-8")
    seal_root = out / "seal"
    seal_root.mkdir(parents=True)
    (seal_root / "run_seal.json").write_text(json.dumps(_valid_seal_payload()), encoding="utf-8")

    cfg = {"paths": {"output_root": str(out)}, "export": {}, "seal": {}, "gate": {"require_verify_pass": True}}
    result = run_gate_stage(cfg)
    assert result["pass"] is False
    assert any(c["id"] == "ci:verify_pass" and not c["ok"] for c in json.loads(Path(result["gate_path"]).read_text(encoding="utf-8"))["checks"])

    verify_root = out / "verify"
    verify_root.mkdir(parents=True)
    (verify_root / "verify_report.json").write_text(json.dumps({"pass": True}), encoding="utf-8")
    result2 = run_gate_stage(cfg)
    assert result2["pass"] is True
