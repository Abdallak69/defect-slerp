import json
from pathlib import Path

import pytest

from defectslerp.orchestration.digest_stage import resolve_digest_root, run_digest_stage


def test_resolve_digest_root(tmp_path: Path) -> None:
    cfg = {"paths": {"output_root": str(tmp_path / "out")}, "digest": {}}
    assert resolve_digest_root(cfg) == tmp_path / "out" / "digest"


def test_run_digest_stage_dry_run(tmp_path: Path) -> None:
    cfg = {"paths": {"output_root": str(tmp_path / "out")}, "digest": {"dry_run": True}}
    result = run_digest_stage(cfg)
    assert result["dry_run"] is True
    assert "targets" in result
    assert set(result["targets"]) == {
        "witness_manifest",
        "finish_manifest",
        "index_manifest",
        "index_jsonl",
    }


def test_run_digest_stage_missing_index_manifest_raises(tmp_path: Path) -> None:
    out = tmp_path / "outputs"
    out.mkdir(parents=True)
    cfg = {"paths": {"output_root": str(out)}, "digest": {}}
    with pytest.raises(FileNotFoundError, match="index"):
        run_digest_stage(cfg)


def test_run_digest_stage_missing_tail_with_allow_missing(tmp_path: Path) -> None:
    out = tmp_path / "outputs"
    (out / "index").mkdir(parents=True)
    (out / "index" / "run_index.json").write_text("{}", encoding="utf-8")
    cfg = {"paths": {"output_root": str(out)}, "digest": {"allow_missing": True}}
    result = run_digest_stage(cfg)
    assert result["dry_run"] is False
    data = json.loads(Path(result["manifest_path"]).read_text(encoding="utf-8"))
    assert data["missing_keys"]
    assert len(data["aggregate_sha256"]) == 64
def test_run_digest_stage_ok(tmp_path: Path) -> None:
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

    cfg = {"paths": {"output_root": str(out)}, "witness": {}, "finish": {}, "index": {}, "digest": {}}
    result = run_digest_stage(cfg)
    assert result["dry_run"] is False
    assert len(result["aggregate_sha256"]) == 64
    payload = json.loads(Path(result["manifest_path"]).read_text(encoding="utf-8"))
    assert payload["files"]["witness_manifest"]["present"] is True
    assert "missing_keys" not in payload


def test_run_digest_stage_strict_missing_raises(tmp_path: Path) -> None:
    out = tmp_path / "outputs"
    (out / "index").mkdir(parents=True)
    (out / "index" / "run_index.json").write_text("{}", encoding="utf-8")
    cfg = {"paths": {"output_root": str(out)}, "digest": {"allow_missing": False}}
    with pytest.raises(FileNotFoundError, match="allow_missing"):
        run_digest_stage(cfg)
