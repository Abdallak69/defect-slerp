import csv
import json
from pathlib import Path

import pytest

from defectslerp.eval.figures import build_macro_f1_chart
from defectslerp.orchestration.figures_stage import run_figures_stage


def test_build_macro_f1_chart_writes_png(tmp_path: Path) -> None:
    pytest.importorskip("matplotlib.pyplot")
    csv_path = tmp_path / "results.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(
            fh,
            fieldnames=[
                "condition",
                "seed",
                "macro_f1",
                "accuracy",
                "balanced_accuracy",
                "auroc_ovr_macro",
            ],
        )
        w.writeheader()
        w.writerow(
            {
                "condition": "E2",
                "seed": 42,
                "macro_f1": "0.5",
                "accuracy": "0.9",
                "balanced_accuracy": "0.88",
                "auroc_ovr_macro": "",
            }
        )
        w.writerow(
            {
                "condition": "E3",
                "seed": 42,
                "macro_f1": "0.6",
                "accuracy": "0.91",
                "balanced_accuracy": "0.89",
                "auroc_ovr_macro": "",
            }
        )
    out = tmp_path / "f4.png"
    meta = build_macro_f1_chart(csv_path, out, title="t")
    assert out.is_file()
    assert set(meta["conditions"]) == {"E2", "E3"}


def test_run_figures_stage_dry_run(tmp_path: Path) -> None:
    cfg = {
        "paths": {"output_root": str(tmp_path / "out"), "paper_root": str(tmp_path / "paper")},
        "figures": {"dry_run": True},
    }
    result = run_figures_stage(cfg)
    assert result["dry_run"] is True


def test_run_figures_stage_requires_results_csv(tmp_path: Path) -> None:
    cfg = {
        "paths": {"output_root": str(tmp_path / "out"), "paper_root": str(tmp_path / "paper")},
        "figures": {"dry_run": False},
    }
    with pytest.raises(FileNotFoundError, match="results.csv"):
        run_figures_stage(cfg)


def test_run_figures_stage_integration(tmp_path: Path) -> None:
    pytest.importorskip("matplotlib.pyplot")
    out = tmp_path / "outputs"
    out.mkdir(parents=True)
    csv_path = out / "results.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(
            fh,
            fieldnames=[
                "condition",
                "seed",
                "macro_f1",
                "accuracy",
                "balanced_accuracy",
                "auroc_ovr_macro",
            ],
        )
        w.writeheader()
        w.writerow(
            {
                "condition": "aggregate",
                "seed": 42,
                "macro_f1": "0.7",
                "accuracy": "0.9",
                "balanced_accuracy": "0.88",
                "auroc_ovr_macro": "",
            }
        )

    paper = tmp_path / "paper"
    cfg = {
        "paths": {"output_root": str(out), "paper_root": str(paper)},
        "figures": {"dry_run": False},
    }
    result = run_figures_stage(cfg)
    assert Path(result["macro_f1_chart"]).is_file()
    manifest = json.loads(Path(result["manifest_path"]).read_text(encoding="utf-8"))
    assert manifest["chart"]["out_path"] == result["macro_f1_chart"]
