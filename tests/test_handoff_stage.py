import hashlib
import json
from pathlib import Path

import pytest

from defectslerp.orchestration.handoff_stage import resolve_handoff_root, run_handoff_stage


def test_resolve_handoff_root(tmp_path: Path) -> None:
    cfg = {"paths": {"output_root": str(tmp_path / "out")}, "handoff": {}}
    assert resolve_handoff_root(cfg) == tmp_path / "out" / "handoff"


def test_run_handoff_stage_dry_run(tmp_path: Path) -> None:
    out = tmp_path / "outputs"
    pack = out / "pack"
    pack.mkdir(parents=True)
    zip_path = pack / "snap.zip"
    zip_path.write_bytes(b"x")
    sha = hashlib.sha256(b"x").hexdigest()
    (pack / "run_pack.json").write_text(
        json.dumps({"zip_path": str(zip_path), "sha256": sha}),
        encoding="utf-8",
    )
    cfg = {"paths": {"output_root": str(out)}, "pack": {}, "handoff": {"dry_run": True}}
    result = run_handoff_stage(cfg)
    assert result["dry_run"] is True
    assert result["zip_path_planned"] == str(zip_path)


def test_run_handoff_stage_rejects_escape(tmp_path: Path) -> None:
    out = tmp_path / "outputs"
    out.mkdir(parents=True)
    cfg = {
        "paths": {"output_root": str(out)},
        "handoff": {"subdir": "../evil", "dry_run": True},
    }
    with pytest.raises(ValueError, match="escapes"):
        run_handoff_stage(cfg)


def test_run_handoff_stage_sha_mismatch(tmp_path: Path) -> None:
    out = tmp_path / "outputs"
    pack = out / "pack"
    pack.mkdir(parents=True)
    zip_path = pack / "snap.zip"
    zip_path.write_bytes(b"content")
    (pack / "run_pack.json").write_text(
        json.dumps({"zip_path": str(zip_path), "sha256": "a" * 64}),
        encoding="utf-8",
    )
    cfg = {"paths": {"output_root": str(out)}, "pack": {}, "handoff": {}}
    with pytest.raises(ValueError, match="mismatch"):
        run_handoff_stage(cfg)


def test_run_handoff_stage_copies(tmp_path: Path) -> None:
    out = tmp_path / "outputs"
    pack = out / "pack"
    pack.mkdir(parents=True)
    zip_path = pack / "snap.zip"
    zip_path.write_bytes(b"zip-bytes")
    sha = hashlib.sha256(b"zip-bytes").hexdigest()
    (pack / "run_pack.json").write_text(
        json.dumps({"zip_path": str(zip_path), "sha256": sha}),
        encoding="utf-8",
    )
    cfg = {"paths": {"output_root": str(out)}, "pack": {}, "handoff": {"subdir": "v1"}}
    result = run_handoff_stage(cfg)
    dest = Path(result["dest_dir"])
    assert (dest / "bundle.zip").read_bytes() == b"zip-bytes"
    assert (dest / "run_pack.json").is_file()
    assert Path(result["manifest_path"]).is_file()
