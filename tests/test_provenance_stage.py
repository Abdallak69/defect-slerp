import json
from pathlib import Path

import pytest

from defectslerp.orchestration.provenance_stage import resolve_provenance_root, run_provenance_stage


def test_resolve_provenance_root(tmp_path: Path) -> None:
    cfg = {"paths": {"output_root": str(tmp_path / "out")}, "provenance": {}}
    assert resolve_provenance_root(cfg) == tmp_path / "out" / "provenance"


def test_run_provenance_stage_dry_run(tmp_path: Path) -> None:
    cfg = {"paths": {"output_root": str(tmp_path / "out")}, "provenance": {"dry_run": True}}
    result = run_provenance_stage(cfg)
    assert result["dry_run"] is True


def test_run_provenance_stage_writes_manifest(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(
        "defectslerp.orchestration.provenance_stage._pip_freeze",
        lambda max_lines: (["pkg-a==1.0", "pkg-b==2.0"], False),
    )
    monkeypatch.setattr(
        "defectslerp.orchestration.provenance_stage.platform.platform",
        lambda: "test-platform",
    )

    cfg = {
        "paths": {"output_root": str(tmp_path / "outputs")},
        "provenance": {
            "dry_run": False,
            "pip_freeze_max_lines": 500,
            "record_torch": False,
        },
    }
    result = run_provenance_stage(cfg)
    data = json.loads(Path(result["manifest_path"]).read_text(encoding="utf-8"))
    assert data["pip_freeze"] == ["pkg-a==1.0", "pkg-b==2.0"]
    assert data["torch_version"] is None
    assert data["platform"] == "test-platform"
    assert "python_version" in data
