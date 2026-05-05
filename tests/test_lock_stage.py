import json
from pathlib import Path

import pytest

from defectslerp.orchestration.digest_stage import run_digest_stage
from defectslerp.orchestration.lock_stage import resolve_lock_root, run_lock_stage


def test_resolve_lock_root(tmp_path: Path) -> None:
    cfg = {"paths": {"output_root": str(tmp_path / "out")}, "lock": {}}
    assert resolve_lock_root(cfg) == tmp_path / "out" / "lock"


def test_run_lock_stage_dry_run(tmp_path: Path) -> None:
    cfg = {"paths": {"output_root": str(tmp_path / "out")}, "lock": {"dry_run": True}}
    result = run_lock_stage(cfg)
    assert result["dry_run"] is True
    assert "digest_manifest_path" in result


def test_run_lock_stage_missing_digest_raises(tmp_path: Path) -> None:
    out = tmp_path / "outputs"
    out.mkdir(parents=True)
    cfg = {"paths": {"output_root": str(out)}, "lock": {}}
    with pytest.raises(FileNotFoundError, match="digest"):
        run_lock_stage(cfg)


def test_run_lock_stage_aggregate_mismatch_raises(tmp_path: Path) -> None:
    out = tmp_path / "outputs"
    (out / "digest").mkdir(parents=True)
    (out / "digest" / "run_digest.json").write_text(
        json.dumps({"aggregate_sha256": "a" * 64, "files": {}}),
        encoding="utf-8",
    )
    cfg = {"paths": {"output_root": str(out)}, "lock": {}}
    with pytest.raises(RuntimeError, match="tail files changed"):
        run_lock_stage(cfg)


def test_run_lock_stage_ok_after_digest(tmp_path: Path) -> None:
    out = tmp_path / "outputs"
    for sub, name, body in [
        ("witness", "run_witness.json", b'{"x":1}'),
        ("finish", "run_finish.json", b'{"status":"complete"}'),
        ("index", "run_index.json", b"{}"),
        ("index", "runs_index.jsonl", b"{}\n"),
    ]:
        p = out / sub
        p.mkdir(parents=True, exist_ok=True)
        (p / name).write_bytes(body)

    cfg = {
        "paths": {"output_root": str(out)},
        "seed": 1,
        "experiment": {"tier": "tier0"},
        "witness": {},
        "finish": {},
        "index": {},
        "digest": {},
        "lock": {},
    }
    run_digest_stage(cfg)
    result = run_lock_stage(cfg)
    assert result["status"] == "locked"
    data = json.loads(Path(result["manifest_path"]).read_text(encoding="utf-8"))
    assert data["status"] == "locked"
    assert data["digest_aggregate_sha256"] == data["recomputed_aggregate_sha256"]


def test_run_lock_stage_per_file_mismatch_raises(tmp_path: Path) -> None:
    out = tmp_path / "outputs"
    for sub, name, body in [
        ("witness", "run_witness.json", b'{"x":1}'),
        ("finish", "run_finish.json", b'{"status":"complete"}'),
        ("index", "run_index.json", b"{}"),
        ("index", "runs_index.jsonl", b"{}\n"),
    ]:
        p = out / sub
        p.mkdir(parents=True, exist_ok=True)
        (p / name).write_bytes(body)

    cfg = {
        "paths": {"output_root": str(out)},
        "witness": {},
        "finish": {},
        "index": {},
        "digest": {},
        "lock": {},
    }
    run_digest_stage(cfg)
    (out / "witness" / "run_witness.json").write_bytes(b'{"x":2}')
    cfg["lock"] = {"verify_aggregate": False, "verify_per_file_hashes": True}
    with pytest.raises(RuntimeError, match="mismatch"):
        run_lock_stage(cfg)
