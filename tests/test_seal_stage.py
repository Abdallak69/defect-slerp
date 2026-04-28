import json
from pathlib import Path

import pytest

from defectslerp.orchestration.seal_stage import resolve_seal_root, run_seal_stage


def test_resolve_seal_root(tmp_path: Path) -> None:
    cfg = {"paths": {"output_root": str(tmp_path / "out")}, "seal": {}}
    assert resolve_seal_root(cfg) == tmp_path / "out" / "seal"


def test_run_seal_stage_dry_run(tmp_path: Path) -> None:
    cfg = {"paths": {"output_root": str(tmp_path / "out")}, "export": {}, "seal": {"dry_run": True}}
    result = run_seal_stage(cfg)
    assert result["dry_run"] is True
    assert "export_dest" in result
    assert "seal_path" in result


def test_run_seal_stage_rejects_bad_export_subdir(tmp_path: Path) -> None:
    out = tmp_path / "outputs"
    out.mkdir(parents=True)
    cfg = {
        "paths": {"output_root": str(out)},
        "export": {"subdir": "../evil"},
        "seal": {"dry_run": True},
    }
    with pytest.raises(ValueError, match="escapes"):
        run_seal_stage(cfg)


def test_run_seal_stage_missing_export_dir(tmp_path: Path) -> None:
    out = tmp_path / "outputs"
    out.mkdir(parents=True)
    cfg = {"paths": {"output_root": str(out)}, "export": {}, "seal": {}}
    with pytest.raises(FileNotFoundError, match="Export handoff"):
        run_seal_stage(cfg)


def test_run_seal_stage_missing_manifest(tmp_path: Path) -> None:
    out = tmp_path / "outputs"
    handoff = out / "export" / "latest"
    handoff.mkdir(parents=True)
    (handoff / "only.txt").write_text("x", encoding="utf-8")
    cfg = {"paths": {"output_root": str(out)}, "export": {}, "seal": {}}
    with pytest.raises(FileNotFoundError, match="Missing export manifest"):
        run_seal_stage(cfg)


def test_run_seal_stage_writes_manifest(tmp_path: Path) -> None:
    out = tmp_path / "outputs"
    handoff = out / "export" / "latest"
    handoff.mkdir(parents=True)
    (handoff / "a.txt").write_text("alpha", encoding="utf-8")
    (handoff / "b.txt").write_text("beta", encoding="utf-8")
    (handoff / "export_manifest.json").write_text(
        json.dumps({"n_files": 2, "dest_dir": str(handoff)}),
        encoding="utf-8",
    )
    cfg = {"paths": {"output_root": str(out)}, "export": {}, "seal": {}}
    r1 = run_seal_stage(cfg)
    assert r1["dry_run"] is False
    assert r1["n_files"] == 3
    data = json.loads(Path(r1["seal_path"]).read_text(encoding="utf-8"))
    assert data["bundle_sha256"] == r1["bundle_sha256"]
    assert len(data["files"]) == 3
    r2 = run_seal_stage(cfg)
    assert r2["bundle_sha256"] == r1["bundle_sha256"]
