import json
from pathlib import Path

import pytest

from defectslerp.orchestration.verify_stage import resolve_verify_root, run_verify_stage


def test_resolve_verify_root(tmp_path: Path) -> None:
    cfg = {"paths": {"output_root": str(tmp_path / "out")}, "verify": {}}
    assert resolve_verify_root(cfg) == tmp_path / "out" / "verify"


def test_run_verify_stage_dry_run(tmp_path: Path) -> None:
    cfg = {"paths": {"output_root": str(tmp_path / "out")}, "verify": {"dry_run": True}}
    result = run_verify_stage(cfg)
    assert result["dry_run"] is True
    assert not (tmp_path / "out" / "verify").exists()


def test_run_verify_stage_strict_missing_files(tmp_path: Path) -> None:
    out = tmp_path / "outputs"
    out.mkdir(parents=True)
    cfg = {
        "paths": {"output_root": str(out), "paper_root": str(tmp_path / "paper")},
        "bundle": {},
        "verify": {"dry_run": False, "strict": True},
    }
    with pytest.raises(RuntimeError, match="Verify failed"):
        run_verify_stage(cfg)


def test_run_verify_stage_lenient_writes_report(tmp_path: Path) -> None:
    out = tmp_path / "outputs"
    out.mkdir(parents=True)
    cfg = {
        "paths": {"output_root": str(out), "paper_root": str(tmp_path / "paper")},
        "bundle": {},
        "verify": {"dry_run": False, "strict": False},
    }
    result = run_verify_stage(cfg)
    assert result["pass"] is False
    assert result["n_failed"] >= 1
    data = json.loads(Path(result["report_path"]).read_text(encoding="utf-8"))
    assert data["pass"] is False


def test_run_verify_stage_passes(tmp_path: Path) -> None:
    out = tmp_path / "outputs"
    paper = tmp_path / "paper"
    bundle_root = out / "bundle"
    ev = out / "eval"
    ev.mkdir(parents=True)
    (ev / "summary.json").write_text(
        json.dumps({"aggregate": {"n": 1}, "seeds_missing": []}),
        encoding="utf-8",
    )
    (out / "stats.json").write_text("{}", encoding="utf-8")
    (out / "results.csv").write_text("condition,seed\nx,1\n", encoding="utf-8")
    bundle_root.mkdir(parents=True)
    (bundle_root / "bundle_manifest.json").write_text(
        json.dumps({"n_present": 4, "n_total": 4, "missing_required": []}),
        encoding="utf-8",
    )

    cfg = {
        "paths": {"output_root": str(out), "paper_root": str(paper)},
        "bundle": {},
        "figures": {},
        "verify": {"dry_run": False, "strict": True},
    }
    result = run_verify_stage(cfg)
    assert result["pass"] is True
    assert result["n_failed"] == 0
