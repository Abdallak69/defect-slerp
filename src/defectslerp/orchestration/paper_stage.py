"""Assemble Tier-0 paper artifacts from pipeline outputs."""

from __future__ import annotations

import csv
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from defectslerp.orchestration.quality_stage import resolve_quality_output_dir

SECTION_BODIES: dict[str, str] = {
    "introduction.md": """# Introduction

Industrial visual inspection requires robust defect recognition under scarce defective examples.
{intro_scope}
""",
    "method.md": """# Method

**Data.** MVTec AD bottle category with few-shot splits per seed (`data/splits/bottle/`).
The MVTec AD dataset is distributed under CC BY-NC-SA 4.0; generated artifacts are for
non-commercial research use consistent with that license.

**Interpolation.** {interpolation_scope}

**Filtering.** CLIP cosine gate on synthetic PNGs (`filtering.*` thresholds).

**Classification.** ImageNet-pretrained ResNet-18 fine-tuned on train split; test metrics exported by the classify stage.

**Evaluation.** Per-seed metrics aggregated under ``outputs/eval/summary.json`` (Tier 0).

**Generation quality.** RQ3 metrics are written by ``make quality`` under
``outputs/quality/seed_<seed>/<mode>/quality_metrics.json``.
""",
    "experiments.md": """# Experiments

Target experimental conditions include ``E0``–``E4`` (see repository README).
{experiment_scope}

_Seed protocol:_ MVP seeds `{mvp_seeds}` unless overridden in configuration.
""",
    "results.md": """# Results

## Aggregate classification (current pipeline run)

{results_block}

## Generation quality (current quality run)

{quality_block}

See ``tables/main_metrics.md`` for the seed-level table.
See ``tables/quality_metrics.md`` for RQ3 quality metrics.

{results_note}
""",
    "limitations.md": """# Limitations

This Tier-0 study is intentionally scoped to the MVTec AD bottle category, three MVP seeds, and
ResNet-18 evaluation. FID/KID are reported with a real-real floor because the generated sample
sets are small; negative or mixed results are interpreted through paired seed differences rather
than isolated best-seed scores.

{limitations_scope}
""",
    "conclusion.md": """# Conclusion

{conclusion_scope}
""",
}


def _resolve_eval_summary_path(cfg: dict[str, Any]) -> Path:
    root = Path(cfg.get("paths", {}).get("output_root", "outputs"))
    return root / "eval" / "summary.json"


def _resolve_quality_metrics_path(cfg: dict[str, Any]) -> Path:
    return resolve_quality_output_dir(cfg) / "quality_metrics.json"


def _resolve_quality_summary_path(cfg: dict[str, Any]) -> Path:
    root = Path(cfg.get("paths", {}).get("output_root", "outputs"))
    return root / "quality" / "summary.json"


def _resolve_results_csv_path(cfg: dict[str, Any]) -> Path:
    root = Path(cfg.get("paths", {}).get("output_root", "outputs"))
    return root / "results.csv"


def _resolve_stats_json_path(cfg: dict[str, Any]) -> Path:
    root = Path(cfg.get("paths", {}).get("output_root", "outputs"))
    return root / "stats.json"


def _load_eval_summary(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _is_cpu_fallback(cfg: dict[str, Any]) -> bool:
    exp = cfg.get("experiment", {})
    raw = str(exp.get("submission_mode", "")).strip().lower()
    conditions = {str(c).upper() for c in exp.get("conditions", [])}
    return raw in {"cpu_fallback", "pipeline_c_cpu"} or conditions == {"E0", "E2"}


def _cpu_e2_e0_comparison(stats: dict[str, Any] | None) -> dict[str, Any] | None:
    for comp in (stats or {}).get("comparisons") or []:
        if comp.get("high") == "E2" and comp.get("baseline") == "E0":
            return comp
    return None


def _cpu_result_note(stats: dict[str, Any] | None) -> str:
    comp = _cpu_e2_e0_comparison(stats)
    if comp is None:
        return (
            "**Note:** CPU-only submission statistics use only ``E2`` vs ``E0``. "
            "Diffusion-conditioned comparisons are outside this submission."
        )
    effect = comp.get("effect") or {}
    mean_diff = effect.get("mean_diff")
    threshold_pp = comp.get("threshold_pp")
    supported = bool(effect.get("supported", False))
    if mean_diff is None:
        return (
            "**Note:** The CPU fallback experiment is reported through the paired ``E2`` vs ``E0`` "
            "table. No diffusion-conditioned comparison is part of this submission."
        )
    mean_pp = float(mean_diff) * 100.0
    threshold_text = (
        f"the predefined {float(threshold_pp):.1f} percentage point threshold"
        if threshold_pp is not None
        else "the predefined support threshold"
    )
    if supported:
        return (
            f"**Interpretation:** The CPU fallback experiment supports ``E2`` over ``E0`` under "
            f"the configured rule: mean macro-F1 changes by {mean_pp:.1f} percentage points and "
            f"clears {threshold_text}."
        )
    if mean_pp > 0:
        return (
            f"**Interpretation:** The CPU fallback experiment gives a partial but inconclusive "
            f"result. ``E2`` improves over ``E0`` by {mean_pp:.1f} percentage points in mean "
            f"macro-F1, but this is below {threshold_text}. The paired comparison is therefore "
            "not marked as supported."
        )
    return (
        f"**Interpretation:** The CPU fallback experiment is inconclusive or negative. ``E2`` "
        f"changes mean macro-F1 by {mean_pp:.1f} percentage points relative to ``E0`` and does "
        f"not clear {threshold_text}. The paired comparison is therefore not marked as supported."
    )


def _cpu_conclusion(stats: dict[str, Any] | None) -> str:
    comp = _cpu_e2_e0_comparison(stats)
    if comp is None:
        return (
            "The project delivers a working CPU-feasible experimental pipeline for few-shot "
            "industrial defect augmentation. The final claim is limited to reproducible "
            "implementation and evaluation of ``E2`` against ``E0``."
        )
    effect = comp.get("effect") or {}
    mean_diff = effect.get("mean_diff")
    supported = bool(effect.get("supported", False))
    if supported:
        return (
            "The project delivers a working CPU-feasible experimental pipeline for few-shot "
            "industrial defect augmentation. In the current run, VAE-only SLERP augmentation "
            "satisfies the predefined support rule against the real-only baseline."
        )
    if mean_diff is not None and float(mean_diff) > 0:
        return (
            "The project delivers a working CPU-feasible experimental pipeline for few-shot "
            "industrial defect augmentation. The main result is mixed: VAE-only SLERP "
            "augmentation improves the baseline numerically, but not enough to satisfy the "
            "predefined support rule. Future work should test stronger synthetic generation, "
            "larger defect coverage, and GPU-based diffusion-conditioned variants."
        )
    return (
        "The project delivers a working CPU-feasible experimental pipeline for few-shot "
        "industrial defect augmentation. The current VAE-only SLERP result does not satisfy "
        "the predefined support rule, so the contribution is the implemented pipeline and "
        "honest analysis rather than evidence of a reliable improvement."
    )


def _paper_scope(cfg: dict[str, Any], stats: dict[str, Any] | None = None) -> dict[str, str]:
    if _is_cpu_fallback(cfg):
        return {
            "intro_scope": (
                "This CPU-only fallback manuscript studies VAE-only latent SLERP between real "
                "defect exemplars on MVTec AD bottle data. The submitted contribution is the "
                "implemented CPU pipeline and threshold-based evaluation, not a reliable-"
                "improvement claim."
            ),
            "interpolation_scope": (
                "The submitted CPU pipeline uses VAE-only SLERP for ``E2``. GPU-based LoRA and "
                "diffusion-conditioned generation are optional future work and are not required "
                "for this result."
            ),
            "experiment_scope": (
                "This CPU-only submission evaluates the fallback comparison ``E2`` vs ``E0`` "
                "across the MVP seeds. The success rule is the configured paired macro-F1 "
                "threshold, so a numerical increase is not treated as support unless it clears "
                "that threshold."
            ),
            "results_note": _cpu_result_note(stats),
            "limitations_scope": (
                "Diffusion-conditioned augmentation is not evaluated in this CPU-only submission. "
                "That extension requires GPU hardware or a separate "
                "long-running compute environment."
            ),
            "conclusion_scope": _cpu_conclusion(stats),
        }
    return {
        "intro_scope": (
            "This manuscript studies latent-space SLERP between real defect exemplars combined "
            "with diffusion conditioning on MVTec AD bottle data."
        ),
        "interpolation_scope": "VAE-only vs diffusion-conditioned SLERP (`interpolation.mode`).",
        "experiment_scope": "Tier 0 emphasizes the comparison ``E3`` vs ``E2``.",
        "results_note": (
            "**Note:** Paired ``E3`` vs ``E2`` comparisons require ``make tier0`` outputs under "
            "``outputs/eval/conditions/<condition>/summary.json`` for each Tier-0 condition."
        ),
        "limitations_scope": "",
        "conclusion_scope": "Final conclusions are generated from the Tier 0 statistics and quality artifacts.",
    }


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


def _condition_results_block(
    summary: dict[str, Any] | None,
    results_rows: list[dict[str, str]],
) -> str:
    if not results_rows:
        if summary:
            return _macro_f1_summary_block(summary)
        return "_No ``outputs/eval/summary.json`` or ``outputs/results.csv`` found._"

    grouped: dict[str, list[float]] = {}
    for row in results_rows:
        cond = row.get("condition") or "aggregate"
        grouped.setdefault(cond, []).append(float(row.get("macro_f1", 0.0)))

    lines = []
    for cond in sorted(grouped):
        values = grouped[cond]
        mean = sum(values) / len(values)
        if len(values) > 1:
            var = sum((v - mean) ** 2 for v in values) / (len(values) - 1)
            std = var**0.5
        else:
            std = 0.0
        lines.append(f"- **{cond} macro-F1:** {mean:.4f} ± {std:.4f} (n={len(values)})")
    return "\n".join(lines)


def _load_results_rows(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with path.open(encoding="utf-8", newline="") as fh:
        return [dict(row) for row in csv.DictReader(fh)]


def _load_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _quality_value(metrics: dict[str, Any], family: str, key: str) -> float | None:
    value = (metrics.get(family) or {}).get(key)
    return float(value) if value is not None else None


def _quality_metrics_candidates(cfg: dict[str, Any], fallback: dict[str, Any] | None) -> list[dict[str, Any]]:
    root = Path(cfg.get("paths", {}).get("output_root", "outputs"))
    mode = str((cfg.get("quality") or {}).get("mode") or (cfg.get("interpolation") or {}).get("mode") or "").lower()
    found: list[dict[str, Any]] = []
    pattern = f"quality/seed_*/{mode}/quality_metrics.json" if mode else "quality/seed_*/**/quality_metrics.json"
    def sort_key(path: Path) -> tuple[int, str]:
        for part in path.parts:
            if part.startswith("seed_"):
                try:
                    return (int(part.removeprefix("seed_")), path.as_posix())
                except ValueError:
                    break
        return (-1, path.as_posix())

    for path in sorted(root.glob(pattern), key=sort_key):
        payload = _load_json(path)
        if isinstance(payload, dict):
            found.append(payload)
    if found:
        return found
    return [fallback] if fallback else []


def _quality_summary_block(metrics_rows: list[dict[str, Any]]) -> str:
    if not metrics_rows:
        return "_No ``quality_metrics.json`` found. Run ``make quality`` after ``make filter``._"

    fid_values = [v for m in metrics_rows if (v := _quality_value(m, "fid", "real_synthetic")) is not None]
    kid_values = [v for m in metrics_rows if (v := _quality_value(m, "kid", "real_synthetic")) is not None]
    clip_values = [v for m in metrics_rows if (v := _quality_value(m, "clip", "mean")) is not None]
    rq3_values = [(m.get("rq3") or {}).get("supported") for m in metrics_rows]
    lines = []
    lines.append(f"- **Quality runs loaded:** {len(metrics_rows)}")
    if rq3_values:
        lines.append(f"- **RQ3 supported by run:** {rq3_values}")
    if fid_values:
        lines.append(f"- **FID(real, synthetic) mean:** {sum(fid_values) / len(fid_values):.4f}")
    if kid_values:
        lines.append(f"- **KID(real, synthetic) mean:** {sum(kid_values) / len(kid_values):.6f}")
    if clip_values:
        lines.append(f"- **CLIP mean:** {sum(clip_values) / len(clip_values):.4f}")
    return "\n".join(lines)


def _write_main_metrics_table(
    out: Path,
    summary: dict[str, Any] | None,
    results_rows: list[dict[str, str]],
) -> None:
    lines = [
        "# Main metrics (from evaluate stage)",
        "",
        "| Condition | Seed | Macro-F1 | Accuracy | Balanced acc. | AUROC OVR macro |",
        "|-----------|------|----------|----------|---------------|-----------------|",
    ]
    if results_rows:
        for row in results_rows:
            auroc = row.get("auroc_ovr_macro") or "—"
            lines.append(
                f"| {row.get('condition', '—')} | {row.get('seed', '—')} | "
                f"{float(row.get('macro_f1', 0)):.4f} | {float(row.get('accuracy', 0)):.4f} | "
                f"{float(row.get('balanced_accuracy', 0)):.4f} | {auroc} |"
            )
        grouped: dict[str, list[float]] = {}
        for row in results_rows:
            grouped.setdefault(row.get("condition", "aggregate"), []).append(
                float(row.get("macro_f1", 0.0))
            )
        rendered = []
        for condition in sorted(grouped):
            values = grouped[condition]
            rendered.append(f"{condition}={sum(values) / len(values):.4f}")
        if rendered:
            lines.extend(["", "**Mean macro-F1 by condition:** " + ", ".join(rendered)])
    elif not summary or not summary.get("per_seed"):
        lines.append("| — | — | _No data_ | — | — | — |")
    else:
        for row in summary["per_seed"]:
            seed = row.get("seed", "")
            mf1 = row.get("macro_f1", 0.0)
            acc = row.get("accuracy", 0.0)
            bacc = row.get("balanced_accuracy", 0.0)
            lines.append(f"| aggregate | {seed} | {mf1:.4f} | {acc:.4f} | {bacc:.4f} | — |")
    agg = (summary or {}).get("aggregate", {})
    if not results_rows and agg.get("n"):
        lines.extend(
            [
                "",
                f"**Mean macro-F1:** {float(agg.get('macro_f1_mean', 0)):.4f} ± {float(agg.get('macro_f1_std', 0)):.4f}",
            ]
        )
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_stats_table(out: Path, stats: dict[str, Any] | None) -> None:
    lines = [
        "# Paired statistical comparisons",
        "",
        "| High | Baseline | Status | Mean diff | Cohen's d | Sign consistent | Wilcoxon p | Supported |",
        "|------|----------|--------|-----------|-----------|-----------------|------------|-----------|",
    ]
    comparisons = (stats or {}).get("comparisons") or []
    if not comparisons:
        lines.append("| — | — | _No comparisons_ | — | — | — | — | — |")
    for comp in comparisons:
        eff = comp.get("effect") or {}
        wil = comp.get("wilcoxon") or {}
        mean = eff.get("mean_diff")
        dval = eff.get("cohens_d")
        pval = wil.get("pvalue")
        lines.append(
            f"| {comp.get('high', '—')} | {comp.get('baseline', '—')} | {comp.get('status', '—')} | "
            f"{_fmt_float(mean, digits=4)} | "
            f"{_fmt_float(dval, digits=4)} | "
            f"{eff.get('sign_consistent', '—')} | "
            f"{_fmt_float(pval, digits=4, general=True)} | "
            f"{eff.get('supported', '—')} |"
        )
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _fmt_float(value: Any, *, digits: int = 4, general: bool = False) -> str:
    if value is None:
        return "—"
    val = float(value)
    return f"{val:.{digits}g}" if general else f"{val:.{digits}f}"


def _write_quality_metrics_table(out: Path, metrics_rows: list[dict[str, Any]]) -> None:
    lines = [
        "# Generation quality metrics",
        "",
        "| Seed | Mode | Synthetic | Real | FID | FID floor | KID | CLIP mean | RQ3 supported |",
        "|------|------|-----------|------|-----|-----------|-----|-----------|---------------|",
    ]
    if not metrics_rows:
        lines.append("| — | — | _No data_ | — | — | — | — | — | — |")
    else:
        for metrics in sorted(metrics_rows, key=lambda m: (int(m.get("seed", -1)), str(m.get("mode", "")))):
            fid = metrics.get("fid") or {}
            kid = metrics.get("kid") or {}
            clip = metrics.get("clip") or {}
            lines.append(
                f"| {metrics.get('seed', '—')} | {metrics.get('mode', '—')} | "
                f"{metrics.get('n_synthetic', '—')} | {metrics.get('n_real', '—')} | "
                f"{_fmt_float(fid.get('real_synthetic'), digits=4)} | "
                f"{_fmt_float(fid.get('real_real_floor'), digits=4)} | "
                f"{_fmt_float(kid.get('real_synthetic'), digits=6)} | "
                f"{_fmt_float(clip.get('mean'), digits=4)} | "
                f"{(metrics.get('rq3') or {}).get('supported')} |"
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
    quality_path = _resolve_quality_metrics_path(cfg)
    quality_metrics = _load_eval_summary(quality_path)
    quality_summary_path = _resolve_quality_summary_path(cfg)
    quality_summary = _load_json(quality_summary_path)
    if quality_metrics is None and isinstance(quality_summary, dict):
        latest = quality_summary.get("latest")
        if isinstance(latest, dict):
            quality_metrics = latest
    quality_metrics_rows = _quality_metrics_candidates(cfg, quality_metrics)
    results_csv = _resolve_results_csv_path(cfg)
    stats_json = _resolve_stats_json_path(cfg)
    results_rows = _load_results_rows(results_csv)
    stats_payload = _load_json(stats_json)

    exp = cfg.get("experiment", {})
    mvp = ", ".join(str(s) for s in exp.get("mvp_seeds", []))

    if paper_cfg.get("dry_run", False):
        return {
            "dry_run": True,
            "paper_root": paper_root.as_posix(),
            "eval_summary_path": eval_path.as_posix(),
            "eval_summary_found": summary is not None,
            "quality_metrics_path": quality_path.as_posix(),
            "quality_metrics_found": quality_metrics is not None,
            "quality_summary_path": quality_summary_path.as_posix(),
        }

    sections_dir = paper_root / "sections"
    tables_dir = paper_root / "tables"
    figs_dir = paper_root / "figs"
    gen_dir = paper_root / "generated"
    for d in (sections_dir, tables_dir, figs_dir, gen_dir):
        d.mkdir(parents=True, exist_ok=True)

    artifacts: list[str] = []

    scope = _paper_scope(cfg, stats_payload)
    results_block = _condition_results_block(summary, results_rows)
    quality_block = _quality_summary_block(quality_metrics_rows)

    for name, body_template in SECTION_BODIES.items():
        body = body_template.format(
            mvp_seeds=mvp,
            results_block=results_block,
            quality_block=quality_block,
            **scope,
        )
        path = sections_dir / name
        path.write_text(body.strip() + "\n", encoding="utf-8")
        artifacts.append(path.as_posix())

    table_path = tables_dir / "main_metrics.md"
    _write_main_metrics_table(table_path, summary, results_rows)
    artifacts.append(table_path.as_posix())

    stats_table_path = tables_dir / "paired_stats.md"
    _write_stats_table(stats_table_path, stats_payload)
    artifacts.append(stats_table_path.as_posix())

    quality_table_path = tables_dir / "quality_metrics.md"
    _write_quality_metrics_table(quality_table_path, quality_metrics_rows)
    artifacts.append(quality_table_path.as_posix())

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
        "quality_metrics_path": quality_path.as_posix(),
        "quality_metrics_loaded": bool(quality_metrics_rows),
        "quality_metrics_count": len(quality_metrics_rows),
        "quality_summary_path": quality_summary_path.as_posix(),
        "quality_summary_loaded": quality_summary is not None,
        "results_csv_path": results_csv.as_posix(),
        "results_csv_loaded": bool(results_rows),
        "stats_json_path": stats_json.as_posix(),
        "stats_json_loaded": stats_payload is not None,
        "tier": (summary or {}).get("tier") or cfg.get("experiment", {}).get("tier"),
        "artifacts": sorted(artifacts),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")

    return {
        "dry_run": False,
        "paper_root": paper_root.as_posix(),
        "eval_summary_used": summary is not None,
        "eval_summary_path": eval_path.as_posix(),
        "quality_metrics_used": quality_metrics is not None,
        "quality_metrics_path": quality_path.as_posix(),
        "manifest_path": manifest_path.as_posix(),
        "figure_note": figure_skip,
    }
