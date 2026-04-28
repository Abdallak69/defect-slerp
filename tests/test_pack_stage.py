import json
from pathlib import Path

import pytest

from defectslerp.orchestration.pack_stage import resolve_pack_root, run_pack_stage


def test_resolve_pack_root(tmp_path: Path) -> None:
    cfg = {"paths": {"output_root": str(tmp_path / "out")}, "pack": {}}
    assert resolve_pack_root(cfg) == tmp_path / "out" / "pack"


def test_run_pack_stage_dry_run(tmp_path: Path) -> None:
    out = tmp_path / "outputs"
    snap = out / "snapshot" / "bundle1"
    snap.mkdir(parents=True)
    (snap / "snapshot_manifest.json").write_text("{}", encoding="utf-8")
    cfg = {
        "paths": {"output_root": str(out)},
        "snapshot": {},
        "pack": {"dry_run": True, "snapshot_subdir": "bundle1"},
    }
    result = run_pack_stage(cfg)
    assert result["dry_run"] is True
    assert "zip_path_planned" in result


def test_run_pack_stage_no_snapshot_raises(tmp_path: Path) -> None:
    out = tmp_path / "outputs"
    out.mkdir(parents=True)
    (out / "snapshot").mkdir(parents=True)
    cfg = {"paths": {"output_root": str(out)}, "snapshot": {}, "pack": {}}
    with pytest.raises(FileNotFoundError, match="No snapshot"):
        run_pack_stage(cfg)


def test_run_pack_stage_rejects_subdir_escape(tmp_path: Path) -> None:
    out = tmp_path / "outputs"
    out.mkdir(parents=True)
    cfg = {
        "paths": {"output_root": str(out)},
        "pack": {"snapshot_subdir": "../evil", "dry_run": True},
    }
    with pytest.raises(ValueError, match="escapes"):
        run_pack_stage(cfg)


def test_run_pack_stage_writes_zip(tmp_path: Path) -> None:
    out = tmp_path / "outputs"
    snap = out / "snapshot" / "mybundle"
    snap.mkdir(parents=True)
    (snap / "snapshot_manifest.json").write_text("{}", encoding="utf-8")
    (snap / "a.txt").write_text("hello", encoding="utf-8")

    cfg = {
        "paths": {"output_root": str(out)},
        "snapshot": {},
        "pack": {"snapshot_subdir": "mybundle"},
    }
    result = run_pack_stage(cfg)
    assert result["dry_run"] is False
    assert Path(result["zip_path"]).is_file()
    assert result["n_zip_members"] == 2
    assert len(result["sha256"]) == 64
    meta = json.loads(Path(result["manifest_path"]).read_text(encoding="utf-8"))
    assert meta["sha256"] == result["sha256"]
