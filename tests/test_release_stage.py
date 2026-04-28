import hashlib
import json
from pathlib import Path

import pytest

from defectslerp.orchestration.release_stage import resolve_release_root, run_release_stage


def test_resolve_release_root(tmp_path: Path) -> None:
    cfg = {"paths": {"output_root": str(tmp_path / "out")}, "release": {}}
    assert resolve_release_root(cfg) == tmp_path / "out" / "release"


def test_run_release_stage_dry_run(tmp_path: Path) -> None:
    cfg = {"paths": {"output_root": str(tmp_path / "out")}, "release": {"dry_run": True}}
    result = run_release_stage(cfg)
    assert result["dry_run"] is True


def test_run_release_stage_requires_archive_manifest(tmp_path: Path) -> None:
    cfg = {"paths": {"output_root": str(tmp_path / "out")}, "release": {"dry_run": False}}
    with pytest.raises(FileNotFoundError, match="archive"):
        run_release_stage(cfg)


def test_run_release_stage_hashes_zip(tmp_path: Path) -> None:
    out = tmp_path / "outputs"
    arc = out / "archive"
    arc.mkdir(parents=True)
    zip_path = arc / "test.zip"
    zip_path.write_bytes(b"fake zip bytes")
    expected = hashlib.sha256(b"fake zip bytes").hexdigest()

    manifest = {"zip_path": str(zip_path), "n_files": 1, "prefer_mirror_used": False}
    (arc / "archive_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    cfg = {
        "paths": {"output_root": str(out), "paper_root": str(tmp_path / "paper")},
        "experiment": {"tier": "tier0"},
        "release": {"dry_run": False, "record_git_revision": False},
        "seed": 42,
    }
    result = run_release_stage(cfg)
    assert result["sha256"] == expected
    rm = json.loads(Path(result["manifest_path"]).read_text(encoding="utf-8"))
    assert rm["sha256"] == expected
    assert Path(result["checksum_path"]).read_text(encoding="utf-8").startswith(expected)
