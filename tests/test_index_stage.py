import json
from pathlib import Path

import pytest

from defectslerp.orchestration.index_stage import resolve_index_root, run_index_stage


def test_resolve_index_root(tmp_path: Path) -> None:
    cfg = {"paths": {"output_root": str(tmp_path / "out")}, "index": {}}
    assert resolve_index_root(cfg) == tmp_path / "out" / "index"


def test_run_index_stage_dry_run(tmp_path: Path) -> None:
    cfg = {"paths": {"output_root": str(tmp_path / "out")}, "index": {"dry_run": True}}
    result = run_index_stage(cfg)
    assert result["dry_run"] is True
    assert "jsonl_path" in result
    assert "finish_manifest_path" in result


def test_run_index_stage_missing_finish_raises(tmp_path: Path) -> None:
    out = tmp_path / "outputs"
    out.mkdir(parents=True)
    (out / "finish").mkdir(parents=True)
    cfg = {"paths": {"output_root": str(out)}, "finish": {}, "index": {}}
    with pytest.raises(FileNotFoundError, match="finish"):
        run_index_stage(cfg)


def test_run_index_stage_incomplete_finish_raises(tmp_path: Path) -> None:
    out = tmp_path / "outputs"
    (out / "finish").mkdir(parents=True)
    (out / "finish" / "run_finish.json").write_text(
        json.dumps({"status": "pending"}),
        encoding="utf-8",
    )
    cfg = {"paths": {"output_root": str(out)}, "finish": {}, "index": {}}
    with pytest.raises(RuntimeError, match="status=complete"):
        run_index_stage(cfg)


def test_run_index_stage_ok(tmp_path: Path) -> None:
    out = tmp_path / "outputs"
    (out / "finish").mkdir(parents=True)
    (out / "finish" / "run_finish.json").write_text(
        json.dumps(
            {
                "status": "complete",
                "completed_at_utc": "2020-01-01T00:00:00+00:00",
                "witness_manifest_path": "/w",
                "bundle_sha256_verified": True,
            }
        ),
        encoding="utf-8",
    )
    cfg = {"paths": {"output_root": str(out)}, "seed": 7, "experiment": {"tier": "tier0"}, "finish": {}, "index": {}}
    result = run_index_stage(cfg)
    assert result["dry_run"] is False
    jsonl = Path(result["jsonl_path"])
    assert jsonl.is_file()
    lines = jsonl.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    row = json.loads(lines[0])
    assert row["config_seed"] == 7
    assert row["tier"] == "tier0"
    man = json.loads(Path(result["manifest_path"]).read_text(encoding="utf-8"))
    assert man["line_appended"] is True
