import json
import zipfile
from pathlib import Path

import pytest

from defectslerp.orchestration.archive_stage import resolve_archive_root, run_archive_stage


def test_resolve_archive_root(tmp_path: Path) -> None:
    cfg = {"paths": {"output_root": str(tmp_path / "out")}, "archive": {}}
    assert resolve_archive_root(cfg) == tmp_path / "out" / "archive"


def test_run_archive_stage_dry_run(tmp_path: Path) -> None:
    cfg = {"paths": {"output_root": str(tmp_path / "out")}, "archive": {"dry_run": True}}
    result = run_archive_stage(cfg)
    assert result["dry_run"] is True


def test_run_archive_stage_empty_raises(tmp_path: Path) -> None:
    out = tmp_path / "outputs"
    out.mkdir(parents=True)
    cfg = {
        "paths": {"output_root": str(out), "paper_root": str(tmp_path / "paper")},
        "archive": {"dry_run": False, "prefer_mirror": True},
    }
    with pytest.raises(FileNotFoundError, match="Nothing to archive"):
        run_archive_stage(cfg)


def test_run_archive_stage_fallback_zip(tmp_path: Path) -> None:
    out = tmp_path / "outputs"
    paper = tmp_path / "paper"
    (out / "eval").mkdir(parents=True)
    (out / "eval" / "summary.json").write_text('{"aggregate":{"n":1}}', encoding="utf-8")
    (out / "stats.json").write_text("{}", encoding="utf-8")
    (out / "results.csv").write_text("a,b\n1,2\n", encoding="utf-8")
    (paper / "generated").mkdir(parents=True)
    (paper / "generated" / "build_manifest.json").write_text("{}", encoding="utf-8")
    br = out / "bundle"
    br.mkdir(parents=True)
    (br / "bundle_manifest.json").write_text('{"n_present":1,"n_total":1}', encoding="utf-8")
    vr = out / "verify"
    vr.mkdir(parents=True)
    (vr / "verify_report.json").write_text('{"pass":true}', encoding="utf-8")

    cfg = {
        "paths": {"output_root": str(out), "paper_root": str(paper)},
        "bundle": {},
        "figures": {},
        "archive": {"dry_run": False, "prefer_mirror": True, "include_report": False},
    }
    result = run_archive_stage(cfg)
    assert result["n_files"] >= 4
    assert Path(result["zip_path"]).is_file()
    with zipfile.ZipFile(result["zip_path"], "r") as zf:
        names = zf.namelist()
        assert any("eval/summary.json" in n for n in names)


def test_run_archive_stage_prefers_mirror(tmp_path: Path) -> None:
    out = tmp_path / "outputs"
    mirror_f = out / "bundle" / "mirror" / "outputs" / "x.txt"
    mirror_f.parent.mkdir(parents=True)
    mirror_f.write_text("ok", encoding="utf-8")

    cfg = {
        "paths": {"output_root": str(out), "paper_root": str(tmp_path / "paper")},
        "archive": {"dry_run": False},
    }
    result = run_archive_stage(cfg)
    with zipfile.ZipFile(result["zip_path"], "r") as zf:
        assert "mirror/outputs/x.txt" in zf.namelist()
    man = json.loads(Path(result["manifest_path"]).read_text(encoding="utf-8"))
    assert man["prefer_mirror_used"] is True


def test_run_archive_stage_fail_if_verify_failed(tmp_path: Path) -> None:
    out = tmp_path / "outputs"
    vr = out / "verify"
    vr.mkdir(parents=True)
    (vr / "verify_report.json").write_text('{"pass":false}', encoding="utf-8")
    mirror_f = out / "bundle" / "mirror" / "a.txt"
    mirror_f.parent.mkdir(parents=True)
    mirror_f.write_text("x", encoding="utf-8")

    cfg = {
        "paths": {"output_root": str(out), "paper_root": str(tmp_path / "paper")},
        "archive": {"dry_run": False, "fail_if_verify_failed": True},
    }
    with pytest.raises(RuntimeError, match="verify_report"):
        run_archive_stage(cfg)
