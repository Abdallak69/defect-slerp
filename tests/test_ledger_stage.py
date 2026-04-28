import json
from pathlib import Path

import pytest

from defectslerp.orchestration.ledger_stage import resolve_ledger_file, run_ledger_stage


def test_resolve_ledger_file(tmp_path: Path) -> None:
    cfg = {"paths": {"output_root": str(tmp_path / "out")}, "ledger": {}}
    assert resolve_ledger_file(cfg) == tmp_path / "out" / "ledger" / "runs.jsonl"


def test_run_ledger_stage_dry_run(tmp_path: Path) -> None:
    cfg = {"paths": {"output_root": str(tmp_path / "out")}, "ledger": {"dry_run": True}}
    result = run_ledger_stage(cfg)
    assert result["dry_run"] is True


def test_run_ledger_stage_requires_release(tmp_path: Path) -> None:
    cfg = {
        "paths": {"output_root": str(tmp_path / "out")},
        "ledger": {"dry_run": False, "require_release": True},
    }
    with pytest.raises(FileNotFoundError, match="release"):
        run_ledger_stage(cfg)


def test_run_ledger_stage_append(tmp_path: Path) -> None:
    out = tmp_path / "outputs"
    rel = out / "release"
    rel.mkdir(parents=True)
    (rel / "release_manifest.json").write_text(
        json.dumps(
            {
                "sha256": "abc",
                "zip_path": "/tmp/z.zip",
                "zip_bytes": 10,
                "git_revision": None,
            }
        ),
        encoding="utf-8",
    )

    cfg = {
        "paths": {"output_root": str(out)},
        "experiment": {"tier": "tier0"},
        "ledger": {"dry_run": False, "require_release": True},
        "seed": 42,
    }
    result = run_ledger_stage(cfg)
    path = Path(result["ledger_path"])
    lines = path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    row = json.loads(lines[0])
    assert row["sha256"] == "abc"
    assert row["tier"] == "tier0"


def test_run_ledger_stage_optional_without_release(tmp_path: Path) -> None:
    out = tmp_path / "outputs"
    out.mkdir(parents=True)
    cfg = {
        "paths": {"output_root": str(out)},
        "experiment": {"tier": "tier0"},
        "ledger": {"dry_run": False, "require_release": False},
        "seed": 7,
    }
    run_ledger_stage(cfg)
    data = json.loads((out / "ledger" / "runs.jsonl").read_text(encoding="utf-8").strip())
    assert data["config_seed"] == 7
    assert "sha256" not in data
