import csv
import json
from pathlib import Path

import pytest
from PIL import Image

from defectslerp.eval.figures import (
    build_macro_f1_chart,
    build_per_class_heatmap,
    build_qualitative_grid,
)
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


def test_build_qualitative_grid_writes_png(tmp_path: Path) -> None:
    src_a = tmp_path / "a.png"
    src_b = tmp_path / "b.png"
    out_1 = tmp_path / "o1.png"
    out_2 = tmp_path / "o2.png"
    for path, color in [
        (src_a, (255, 0, 0)),
        (src_b, (0, 0, 255)),
        (out_1, (128, 0, 0)),
        (out_2, (0, 0, 128)),
    ]:
        Image.new("RGB", (16, 16), color=color).save(path)

    out = tmp_path / "grid.png"
    build_qualitative_grid([(src_a, src_b)], [0.25, 0.75], out, {"E2": [out_1, out_2]})
    assert out.is_file()


def test_build_per_class_heatmap_writes_png(tmp_path: Path) -> None:
    pytest.importorskip("matplotlib.pyplot")
    csv_path = tmp_path / "results.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(
            fh,
            fieldnames=["condition", "seed", "good_f1", "broken_large_f1"],
        )
        w.writeheader()
        w.writerow({"condition": "E2", "seed": 42, "good_f1": "0.8", "broken_large_f1": "0.4"})
        w.writerow({"condition": "E3", "seed": 42, "good_f1": "0.9", "broken_large_f1": "0.6"})

    out = tmp_path / "heatmap.png"
    build_per_class_heatmap(csv_path, out)
    assert out.is_file()
