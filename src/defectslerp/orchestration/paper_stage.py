"""Assemble Tier-0 paper scaffolding from pipeline outputs (eval summary + templates)."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SECTION_BODIES: dict[str, str] = {
    "introduction.md": """# Introduction

Industrial visual inspection requires robust defect recognition under scarce defective examples.
This manuscript studies latent-space SLERP between real defect exemplars combined with diffusion
conditioning on MVTec AD bottle data.
""",
    "method.md": """# Method

**Data.** MVTec AD bottle category with few-shot splits per seed (`data/splits/bottle/`).

**Interpolation.** VAE-only vs diffusion-conditioned SLERP (`interpolation.mode`).

**Filtering.** CLIP cosine gate on synthetic PNGs (`filtering.*` thresholds).

**Classification.** ImageNet-pretrained ResNet-18 fine-tuned on train split; test metrics exported by the classify stage.

**Evaluation.** Per-seed metrics aggregated under ``outputs/eval/summary.json`` (Tier 0).
""",
    "experiments.md": """# Experiments

Target experimental conditions include ``E0``–``E4`` (see repository README).
Tier 0 emphasizes the comparison ``E3`` vs ``E2`` once per-condition training runs are wired.

_Seed protocol:_ MVP seeds `{mvp_seeds}` unless overridden in configuration.
""",
    "results.md": """# Results

## Aggregate classification (current pipeline run)

{macro_f1_block}

See ``tables/main_metrics.md`` for the seed-level table.

**Note:** Paired ``E3`` vs ``E2`` comparisons require separate classify metrics per condition;
the evaluate stage presently aggregates a single classifier outcome per seed.
""",
    "conclusion.md": """# Conclusion

Template conclusion pending final Tier 0 runs and qualitative inspection of filtered synthetic blends.
""",
}


def _resolve_eval_summary_path(cfg: dict[str, Any]) -> Path:
    root = Path(cfg.get("paths", {}).get("output_root", "outputs"))
    return root / "eval" / "summary.json"


def _load_eval_summary(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _macro_f1_summary_block(summary: dict[str, Any]) -> str:
    agg = summary.get("aggregate", {})
    mean = agg.get("macro_f1_mean")
    std = agg.get("macro_f1_std")
    n = agg.get("n")
    if mean is None:
        return "_No aggregate metrics found._"
    line = f"- **Macro-F1 (mean ± std across seeds):** {float(mean):.4f} ± {float(std):.4f} (n={n})"
    missing = summary.get("seeds_missing") or []
    if missing:
        line += f"\n- **Missing classify outputs for seeds:** {missing}"
    return line


def _write_main_metrics_table(out: Path, summary: dict[str, Any] | None) -> None:
    lines = [
        "# Main metrics (from evaluate stage)",
        "",
        "| Seed | Macro-F1 | Accuracy | Balanced acc. |",
        "|------|----------|----------|---------------|",
    ]
    if not summary or not summary.get("per_seed"):
        lines.append("| — | _No data_ | — | — |")
    else:
        for row in summary["per_seed"]:
            seed = row.get("seed", "")
            mf1 = row.get("macro_f1", 0.0)
            acc = row.get("accuracy", 0.0)
            bacc = row.get("balanced_accuracy", 0.0)
            lines.append(f"| {seed} | {mf1:.4f} | {acc:.4f} | {bacc:.4f} |")
    agg = (summary or {}).get("aggregate", {})
    if agg.get("n"):
        lines.extend(
            [
                "",
                f"**Mean macro-F1:** {float(agg.get('macro_f1_mean', 0)):.4f} ± {float(agg.get('macro_f1_std', 0)):.4f}",
            ]
        )
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_macro_f1_figure(out_path: Path, summary: dict[str, Any] | None) -> str | None:
    """Return skip reason if figure was not written."""
    if not summary or not summary.get("per_seed"):
        return "no per_seed metrics"
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return "matplotlib not installed (optional; install eval extras)"

    rows = summary["per_seed"]
    seeds = [str(r["seed"]) for r in rows]
    scores = [float(r["macro_f1"]) for r in rows]

    fig, ax = plt.subplots(figsize=(max(4.0, len(seeds) * 1.2), 3.2))
    ax.bar(seeds, scores, color="steelblue")
    ax.set_ylim(0.0, 1.0)
    ax.set_xlabel("Seed")
    ax.set_ylabel("Test macro-F1")
    ax.set_title("Classifier test macro-F1 by seed")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return None


def run_paper_stage(cfg: dict[str, Any]) -> dict[str, Any]:
    """Write section templates, tables, optional figure, and build manifest under ``paper_root``."""
    paper_cfg = cfg.get("paper", {})
    paper_root = Path(cfg.get("paths", {}).get("paper_root", "paper"))
    eval_path = _resolve_eval_summary_path(cfg)
    summary = _load_eval_summary(eval_path)

    exp = cfg.get("experiment", {})
    mvp = ", ".join(str(s) for s in exp.get("mvp_seeds", []))

    if paper_cfg.get("dry_run", False):
        return {
            "dry_run": True,
            "paper_root": paper_root.as_posix(),
            "eval_summary_path": eval_path.as_posix(),
            "eval_summary_found": summary is not None,
        }

    sections_dir = paper_root / "sections"
    tables_dir = paper_root / "tables"
    figs_dir = paper_root / "figs"
    gen_dir = paper_root / "generated"
    for d in (sections_dir, tables_dir, figs_dir, gen_dir):
        d.mkdir(parents=True, exist_ok=True)

    artifacts: list[str] = []

    macro_block = _macro_f1_summary_block(summary) if summary else "_No ``outputs/eval/summary.json`` found. Run ``make evaluate`` first._"

    for name, body_template in SECTION_BODIES.items():
        body = body_template.format(mvp_seeds=mvp, macro_f1_block=macro_block)
        path = sections_dir / name
        path.write_text(body.strip() + "\n", encoding="utf-8")
        artifacts.append(path.as_posix())

    table_path = tables_dir / "main_metrics.md"
    _write_main_metrics_table(table_path, summary)
    artifacts.append(table_path.as_posix())

    figure_skip: str | None = None
    fig_path = figs_dir / "macro_f1_by_seed.png"
    figure_skip = _write_macro_f1_figure(fig_path, summary)
    if figure_skip:
        placeholder = figs_dir / "macro_f1_by_seed.placeholder.txt"
        placeholder.write_text(
            f"Figure not generated: {figure_skip}\n",
            encoding="utf-8",
        )
        artifacts.append(placeholder.as_posix())
    else:
        artifacts.append(fig_path.as_posix())

    manifest_path = gen_dir / "build_manifest.json"
    artifacts.append(manifest_path.as_posix())
    manifest = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "eval_summary_path": eval_path.as_posix(),
        "eval_summary_loaded": summary is not None,
        "tier": (summary or {}).get("tier") or cfg.get("experiment", {}).get("tier"),
        "artifacts": sorted(artifacts),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")

    return {
        "dry_run": False,
        "paper_root": paper_root.as_posix(),
        "eval_summary_used": summary is not None,
        "eval_summary_path": eval_path.as_posix(),
        "manifest_path": manifest_path.as_posix(),
        "figure_note": figure_skip,
    }
