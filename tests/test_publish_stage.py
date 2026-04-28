import json
from pathlib import Path

import pytest

from defectslerp.orchestration.publish_stage import resolve_publish_root, run_publish_stage


def test_resolve_publish_root(tmp_path: Path) -> None:
    cfg = {"paths": {"output_root": str(tmp_path / "out")}, "publish": {}}
    assert resolve_publish_root(cfg) == tmp_path / "out" / "publish"


def test_run_publish_stage_dry_run(tmp_path: Path) -> None:
    cfg = {"paths": {"output_root": str(tmp_path / "out")}, "export": {}, "publish": {"dry_run": True}}
    result = run_publish_stage(cfg)
    assert result["dry_run"] is True
    assert "manifest_path" in result


def test_run_publish_stage_non_strict_writes(tmp_path: Path) -> None:
    out = tmp_path / "outputs"
    out.mkdir(parents=True)
    cfg = {"paths": {"output_root": str(out)}, "export": {}, "publish": {"strict": False}}
    result = run_publish_stage(cfg)
    assert result["dry_run"] is False
    assert result["n_present"] < result["n_total"]
    data = json.loads(Path(result["manifest_path"]).read_text(encoding="utf-8"))
    assert data["n_total"] == len(data["artifacts"])


def test_run_publish_stage_strict_raises(tmp_path: Path) -> None:
    out = tmp_path / "outputs"
    out.mkdir(parents=True)
    cfg = {"paths": {"output_root": str(out)}, "export": {}, "publish": {"strict": True}}
    with pytest.raises(RuntimeError, match="strict"):
        run_publish_stage(cfg)


def test_run_publish_stage_strict_rejects_empty_receipt(tmp_path: Path) -> None:
    out = tmp_path / "outputs"
    handoff = out / "export" / "latest"
    handoff.mkdir(parents=True)
    (handoff / "export_manifest.json").write_text("{}", encoding="utf-8")
    (out / "seal").mkdir(parents=True)
    (out / "seal" / "run_seal.json").write_text("{}", encoding="utf-8")
    (out / "gate").mkdir(parents=True)
    (out / "gate" / "run_gate.json").write_text("{}", encoding="utf-8")
    (out / "receipt").mkdir(parents=True)
    (out / "receipt" / "runs.jsonl").write_text("", encoding="utf-8")

    cfg = {"paths": {"output_root": str(out)}, "export": {}, "publish": {"strict": True}}
    with pytest.raises(RuntimeError, match="receipt_log_empty"):
        run_publish_stage(cfg)


def test_run_publish_stage_strict_ok(tmp_path: Path) -> None:
    out = tmp_path / "outputs"
    handoff = out / "export" / "latest"
    handoff.mkdir(parents=True)
    (handoff / "export_manifest.json").write_text("{}", encoding="utf-8")
    (out / "seal").mkdir(parents=True)
    (out / "seal" / "run_seal.json").write_text("{}", encoding="utf-8")
    (out / "gate").mkdir(parents=True)
    (out / "gate" / "run_gate.json").write_text("{}", encoding="utf-8")
    (out / "receipt").mkdir(parents=True)
    (out / "receipt" / "runs.jsonl").write_text("{}\n", encoding="utf-8")

    cfg = {"paths": {"output_root": str(out)}, "export": {}, "seal": {}, "gate": {}, "receipt": {}, "publish": {"strict": True}}
    result = run_publish_stage(cfg)
    assert result["n_present"] >= 4
    data = json.loads(Path(result["manifest_path"]).read_text(encoding="utf-8"))
    by_id = {a["id"]: a for a in data["artifacts"]}
    assert by_id["export_manifest"]["exists"] is True
    assert by_id["receipt_log"]["exists"] is True
