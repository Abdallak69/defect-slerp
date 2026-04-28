import json
from pathlib import Path

import pytest

from defectslerp.orchestration.bundle_stage import resolve_bundle_root, run_bundle_stage


def test_resolve_bundle_root_default(tmp_path: Path) -> None:
    cfg = {"paths": {"output_root": str(tmp_path / "out")}, "bundle": {}}
    assert resolve_bundle_root(cfg) == tmp_path / "out" / "bundle"


def test_run_bundle_stage_dry_run(tmp_path: Path) -> None:
    cfg = {
        "paths": {"output_root": str(tmp_path / "out"), "paper_root": str(tmp_path / "paper")},
        "bundle": {"dry_run": True},
    }
    result = run_bundle_stage(cfg)
    assert result["dry_run"] is True
    assert not (tmp_path / "out" / "bundle").exists()


def test_run_bundle_stage_writes_manifest(tmp_path: Path) -> None:
    out = tmp_path / "outputs"
    paper = tmp_path / "paper"
    for rel in (
        "manifest.json",
        "eval/summary.json",
        "stats.json",
        "results.csv",
        "report/index.md",
    ):
        p = out / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("{}", encoding="utf-8")
    (paper / "generated" / "build_manifest.json").parent.mkdir(parents=True, exist_ok=True)
    (paper / "generated" / "build_manifest.json").write_text("{}", encoding="utf-8")

    cfg = {
        "paths": {"output_root": str(out), "paper_root": str(paper)},
        "bundle": {"dry_run": False, "copy": False},
        "figures": {"macro_f1_chart_filename": "macro_f1_by_condition.png"},
    }
    result = run_bundle_stage(cfg)
    assert result["dry_run"] is False
    assert result["n_present"] >= 6
    data = json.loads(Path(result["manifest_path"]).read_text(encoding="utf-8"))
    assert data["n_present"] == result["n_present"]


def test_run_bundle_stage_fail_on_missing(tmp_path: Path) -> None:
    out = tmp_path / "outputs"
    out.mkdir(parents=True)
    cfg = {
        "paths": {"output_root": str(out), "paper_root": str(tmp_path / "paper")},
        "bundle": {
            "dry_run": False,
            "required": ["eval_summary"],
            "fail_on_missing": True,
        },
    }
    with pytest.raises(FileNotFoundError, match="eval_summary"):
        run_bundle_stage(cfg)


def test_run_bundle_stage_copy_mirror(tmp_path: Path) -> None:
    out = tmp_path / "outputs"
    paper = tmp_path / "paper"
    (out / "manifest.json").parent.mkdir(parents=True, exist_ok=True)
    (out / "manifest.json").write_text("x", encoding="utf-8")
    cfg = {
        "paths": {"output_root": str(out), "paper_root": str(paper)},
        "bundle": {"dry_run": False, "copy": True},
    }
    result = run_bundle_stage(cfg)
    mirror = Path(result["bundle_root"]) / "mirror" / "outputs" / "manifest.json"
    assert mirror.is_file()
    assert mirror.read_text(encoding="utf-8") == "x"
