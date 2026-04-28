import json
from pathlib import Path

import pytest

from defectslerp.orchestration.snapshot_stage import resolve_snapshot_root, run_snapshot_stage


def test_resolve_snapshot_root(tmp_path: Path) -> None:
    cfg = {"paths": {"output_root": str(tmp_path / "out")}, "snapshot": {}}
    assert resolve_snapshot_root(cfg) == tmp_path / "out" / "snapshot"


def test_run_snapshot_stage_dry_run(tmp_path: Path) -> None:
    cfg = {"paths": {"output_root": str(tmp_path / "out")}, "snapshot": {"dry_run": True}}
    result = run_snapshot_stage(cfg)
    assert result["dry_run"] is True
    assert "dest_dir" in result


def test_run_snapshot_stage_rejects_escape(tmp_path: Path) -> None:
    out = tmp_path / "outputs"
    out.mkdir(parents=True)
    cfg = {
        "paths": {"output_root": str(out)},
        "snapshot": {"subdir": "../evil", "dry_run": True},
    }
    with pytest.raises(ValueError, match="escapes"):
        run_snapshot_stage(cfg)


def test_run_snapshot_stage_raises_when_empty(tmp_path: Path) -> None:
    out = tmp_path / "outputs"
    out.mkdir(parents=True)
    cfg = {"paths": {"output_root": str(out)}, "snapshot": {"subdir": "v1"}}
    with pytest.raises(FileNotFoundError, match="Nothing to snapshot"):
        run_snapshot_stage(cfg)


def test_run_snapshot_stage_copies(tmp_path: Path) -> None:
    out = tmp_path / "outputs"
    (out / "closeout").mkdir(parents=True)
    (out / "closeout" / "run_closeout.json").write_text("{}", encoding="utf-8")
    (out / "publish").mkdir(parents=True)
    (out / "publish" / "run_publish.json").write_text("{}", encoding="utf-8")
    for name in ("seal", "gate"):
        (out / name).mkdir(parents=True)
        (out / name / f"run_{name}.json").write_text("{}", encoding="utf-8")
    handoff = out / "export" / "latest"
    handoff.mkdir(parents=True)
    (handoff / "export_manifest.json").write_text("{}", encoding="utf-8")
    (out / "receipt").mkdir(parents=True)
    (out / "receipt" / "runs.jsonl").write_text("{}\n", encoding="utf-8")

    cfg = {
        "paths": {"output_root": str(out)},
        "closeout": {},
        "publish": {},
        "seal": {},
        "gate": {},
        "export": {},
        "receipt": {},
        "snapshot": {"subdir": "testbundle"},
    }
    result = run_snapshot_stage(cfg)
    dest = Path(result["dest_dir"])
    assert (dest / "run_closeout.json").is_file()
    assert (dest / "receipt_runs.jsonl").is_file()
    man = json.loads(Path(result["manifest_path"]).read_text(encoding="utf-8"))
    assert man["n_files"] >= 6
