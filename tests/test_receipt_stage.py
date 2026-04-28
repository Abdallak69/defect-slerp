import json
from pathlib import Path

import pytest

from defectslerp.orchestration.receipt_stage import resolve_receipt_file, run_receipt_stage


def test_resolve_receipt_file(tmp_path: Path) -> None:
    cfg = {"paths": {"output_root": str(tmp_path / "out")}, "receipt": {}}
    assert resolve_receipt_file(cfg) == tmp_path / "out" / "receipt" / "runs.jsonl"


def test_run_receipt_stage_dry_run(tmp_path: Path) -> None:
    cfg = {"paths": {"output_root": str(tmp_path / "out")}, "receipt": {"dry_run": True}}
    result = run_receipt_stage(cfg)
    assert result["dry_run"] is True
    assert "receipt_path" in result


def test_run_receipt_stage_missing_gate(tmp_path: Path) -> None:
    out = tmp_path / "outputs"
    out.mkdir(parents=True)
    cfg = {"paths": {"output_root": str(out)}, "receipt": {}}
    with pytest.raises(FileNotFoundError, match="gate"):
        run_receipt_stage(cfg)


def test_run_receipt_stage_missing_seal(tmp_path: Path) -> None:
    out = tmp_path / "outputs"
    (out / "gate").mkdir(parents=True)
    (out / "gate" / "run_gate.json").write_text(json.dumps({"pass": True}), encoding="utf-8")
    cfg = {"paths": {"output_root": str(out)}, "receipt": {}}
    with pytest.raises(FileNotFoundError, match="seal"):
        run_receipt_stage(cfg)


def test_run_receipt_stage_refuses_failed_gate(tmp_path: Path) -> None:
    out = tmp_path / "outputs"
    (out / "gate").mkdir(parents=True)
    (out / "gate" / "run_gate.json").write_text(json.dumps({"pass": False}), encoding="utf-8")
    (out / "seal").mkdir(parents=True)
    (out / "seal" / "run_seal.json").write_text(
        json.dumps({"bundle_sha256": "a" * 64, "n_files": 1, "export_dest": "/x"}),
        encoding="utf-8",
    )
    cfg = {"paths": {"output_root": str(out)}, "receipt": {}}
    with pytest.raises(RuntimeError, match="Gate did not pass"):
        run_receipt_stage(cfg)


def test_run_receipt_stage_appends(tmp_path: Path) -> None:
    out = tmp_path / "outputs"
    (out / "gate").mkdir(parents=True)
    (out / "gate" / "run_gate.json").write_text(json.dumps({"pass": True}), encoding="utf-8")
    (out / "seal").mkdir(parents=True)
    (out / "seal" / "run_seal.json").write_text(
        json.dumps(
            {
                "bundle_sha256": "b" * 64,
                "n_files": 2,
                "export_dest": str(out / "export" / "latest"),
            }
        ),
        encoding="utf-8",
    )
    cfg = {"paths": {"output_root": str(out)}, "receipt": {"label": "ci"}}
    r1 = run_receipt_stage(cfg)
    r2 = run_receipt_stage(cfg)
    assert r1["receipt_path"] == r2["receipt_path"]
    lines = [ln for ln in Path(r1["receipt_path"]).read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) == 2
    row = json.loads(lines[0])
    assert row["gate_pass"] is True
    assert row["seal_bundle_sha256"] == "b" * 64
    assert row["label"] == "ci"
