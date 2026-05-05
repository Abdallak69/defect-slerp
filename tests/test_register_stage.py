import json
from pathlib import Path

import pytest

from defectslerp.orchestration.register_stage import resolve_register_root, run_register_stage


def test_resolve_register_root(tmp_path: Path) -> None:
    cfg = {"paths": {"output_root": str(tmp_path / "out")}, "register": {}}
    assert resolve_register_root(cfg) == tmp_path / "out" / "register"


def test_run_register_stage_dry_run(tmp_path: Path) -> None:
    cfg = {"paths": {"output_root": str(tmp_path / "out")}, "register": {"dry_run": True}}
    result = run_register_stage(cfg)
    assert result["dry_run"] is True
    assert "certify_manifest_path" in result
    assert "jsonl_path" in result


def test_run_register_stage_missing_certify_raises(tmp_path: Path) -> None:
    out = tmp_path / "outputs"
    out.mkdir(parents=True)
    cfg = {"paths": {"output_root": str(out)}, "register": {}}
    with pytest.raises(FileNotFoundError, match="certify"):
        run_register_stage(cfg)


def test_run_register_stage_bad_certify_status_raises(tmp_path: Path) -> None:
    out = tmp_path / "outputs"
    (out / "certify").mkdir(parents=True)
    (out / "certify" / "run_certify.json").write_text(
        json.dumps({"status": "pending"}),
        encoding="utf-8",
    )
    cfg = {"paths": {"output_root": str(out)}, "certify": {}, "register": {}}
    with pytest.raises(RuntimeError, match="status"):
        run_register_stage(cfg)


def test_run_register_stage_ok(tmp_path: Path) -> None:
    out = tmp_path / "outputs"
    (out / "certify").mkdir(parents=True)
    (out / "certify" / "run_certify.json").write_text(
        json.dumps(
            {
                "status": "certified",
                "ack_manifest_path": "/a/ack.json",
                "digest_aggregate_sha256": "d" * 64,
                "emit_manifest_path": "/e/emit.json",
            }
        ),
        encoding="utf-8",
    )
    cfg = {
        "paths": {"output_root": str(out)},
        "seed": 5,
        "experiment": {"tier": "tier0"},
        "certify": {},
        "register": {},
    }
    result = run_register_stage(cfg)
    assert result["dry_run"] is False
    jl = Path(result["jsonl_path"])
    assert jl.is_file()
    line = jl.read_text(encoding="utf-8").strip()
    row = json.loads(line)
    assert row["config_seed"] == 5
    assert row["digest_aggregate_sha256"] == "d" * 64
    man = json.loads(Path(result["manifest_path"]).read_text(encoding="utf-8"))
    assert man["line_appended"] is True
