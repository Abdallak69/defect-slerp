import hashlib
import json
from pathlib import Path

import pytest

from defectslerp.orchestration.witness_stage import resolve_witness_root, run_witness_stage


def test_resolve_witness_root(tmp_path: Path) -> None:
    cfg = {"paths": {"output_root": str(tmp_path / "out")}, "witness": {}}
    assert resolve_witness_root(cfg) == tmp_path / "out" / "witness"


def test_run_witness_stage_dry_run(tmp_path: Path) -> None:
    cfg = {"paths": {"output_root": str(tmp_path / "out")}, "witness": {"dry_run": True}}
    result = run_witness_stage(cfg)
    assert result["dry_run"] is True
    assert "handoff_manifest_path" in result


def test_run_witness_stage_missing_handoff_raises(tmp_path: Path) -> None:
    out = tmp_path / "outputs"
    out.mkdir(parents=True)
    (out / "handoff").mkdir(parents=True)
    cfg = {"paths": {"output_root": str(out)}, "handoff": {}, "witness": {}}
    with pytest.raises(FileNotFoundError, match="handoff"):
        run_witness_stage(cfg)


def test_run_witness_stage_mismatch_raises(tmp_path: Path) -> None:
    out = tmp_path / "outputs"
    handoff = out / "handoff" / "latest"
    handoff.mkdir(parents=True)
    (handoff / "bundle.zip").write_bytes(b"a")
    (handoff / "handoff_manifest.json").write_text(
        json.dumps(
            {
                "dest_dir": str(handoff),
                "sha256": "b" * 64,
            }
        ),
        encoding="utf-8",
    )
    cfg = {"paths": {"output_root": str(out)}, "handoff": {}, "witness": {}}
    with pytest.raises(ValueError, match="mismatch"):
        run_witness_stage(cfg)


def test_run_witness_stage_ok(tmp_path: Path) -> None:
    out = tmp_path / "outputs"
    handoff = out / "handoff" / "latest"
    handoff.mkdir(parents=True)
    data = b"bundle-bytes"
    sha = hashlib.sha256(data).hexdigest()
    (handoff / "bundle.zip").write_bytes(data)
    (handoff / "handoff_manifest.json").write_text(
        json.dumps({"dest_dir": str(handoff), "sha256": sha}),
        encoding="utf-8",
    )
    cfg = {"paths": {"output_root": str(out)}, "handoff": {}, "witness": {}}
    result = run_witness_stage(cfg)
    assert result["bundle_sha256_verified"] is True
    w = json.loads(Path(result["manifest_path"]).read_text(encoding="utf-8"))
    assert w["bundle_sha256_verified"] is True
