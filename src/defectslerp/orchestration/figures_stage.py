"""Render paper figures from pipeline outputs (after ``stats`` writes ``results.csv``)."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from defectslerp.eval.figures import build_macro_f1_chart


def run_figures_stage(cfg: dict[str, Any]) -> dict[str, Any]:
    """Write macro-F1 chart + manifest under ``paths.paper_root/figs/``."""
    fig_cfg = cfg.get("figures", {})
    output_root = Path(cfg.get("paths", {}).get("output_root", "outputs"))
    paper_root = Path(cfg.get("paths", {}).get("paper_root", "paper"))
    results_csv = output_root / "results.csv"
    figs_dir = paper_root / "figs"
    chart_name = str(fig_cfg.get("macro_f1_chart_filename", "macro_f1_by_condition.png"))
    chart_path = figs_dir / chart_name
    manifest_path = figs_dir / "figures_manifest.json"

    if fig_cfg.get("dry_run", False):
        return {
            "dry_run": True,
            "results_csv": results_csv.as_posix(),
            "macro_f1_chart": chart_path.as_posix(),
            "manifest_path": manifest_path.as_posix(),
        }

    if not results_csv.is_file():
        raise FileNotFoundError(
            f"Missing {results_csv}. Run `make stats` after `evaluate` so results.csv exists."
        )

    title = fig_cfg.get("macro_f1_title")
    chart_meta = build_macro_f1_chart(results_csv, chart_path, title=title)

    artifacts = sorted({chart_meta["out_path"], manifest_path.as_posix()})
    manifest = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "results_csv": results_csv.as_posix(),
        "chart": chart_meta,
        "artifacts": artifacts,
    }
    figs_dir.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")

    return {
        "dry_run": False,
        "results_csv": results_csv.as_posix(),
        "macro_f1_chart": chart_path.as_posix(),
        "manifest_path": manifest_path.as_posix(),
        "conditions_plotted": chart_meta.get("conditions", []),
    }
