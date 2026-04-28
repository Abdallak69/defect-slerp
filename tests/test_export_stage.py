import json
from pathlib import Path

import pytest

from defectslerp.orchestration.export_stage import resolve_export_root, run_export_stage


def test_resolve_export_root(tmp_path: Path) -> None:
    cfg = {"paths": {"output_root": str(tmp_path / "out")}, "export": {}}
    assert resolve_export_root(cfg) == tmp_path / "out" / "export"


def test_run_export_stage_dry_run(tmp_path: Path) -> None:
    cfg = {"paths": {"output_root": str(tmp_path / "out")}, "export": {"dry_run": True}}
    result = run_export_stage(cfg)
    assert result["dry_run"] is True


def test_run_export_stage_raises_on_empty(tmp_path: Path) -> None:
    out = tmp_path / "outputs"
    out.mkdir(parents=True)
    cfg = {
        "paths": {"output_root": str(out), "paper_root": str(tmp_path / "paper")},
        "export": {"dry_run": False},
    }
    with pytest.raises(FileNotFoundError, match="Nothing to export"):
        run_export_stage(cfg)


def test_run_export_stage_copies(tmp_path: Path) -> None:
    out = tmp_path / "outputs"
    paper = tmp_path / "paper"
    (out / "complete").mkdir(parents=True)
    (out / "complete" / "run_complete.json").write_text("{}", encoding="utf-8")
    (out / "provenance").mkdir(parents=True)
    (out / "provenance" / "run_provenance.json").write_text("{}", encoding="utf-8")

    cfg = {
        "paths": {"output_root": str(out), "paper_root": str(paper)},
        "figures": {},
        "export": {
            "dry_run": False,
            "include_eval_chain": False,
            "include_report": False,
            "include_figure": False,
        },
    }
    result = run_export_stage(cfg)
    dest = Path(result["dest_dir"])
    assert (dest / "run_complete.json").is_file()
    assert (dest / "run_provenance.json").is_file()
    man = json.loads(Path(result["manifest_path"]).read_text(encoding="utf-8"))
    assert man["n_files"] == 2


def test_export_dest_rejects_escape(tmp_path: Path) -> None:
    out = tmp_path / "outputs"
    out.mkdir(parents=True)
    cfg = {
        "paths": {"output_root": str(out)},
        "export": {"subdir": "../evil", "dry_run": True},
    }
    with pytest.raises(ValueError, match="escapes"):
        run_export_stage(cfg)
