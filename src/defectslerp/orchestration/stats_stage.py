"""Roll eval outputs into CSV + JSON stats (paired contrasts when multi-condition summaries exist)."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from defectslerp.eval.stats import paired_effect_summary, wilcoxon_descriptive


def _read_json(path: Path) -> Any | None:
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _pp_to_unit_delta(pp: float) -> float:
    """Treat config *rq*_threshold_pp values as percentage-point deltas on macro-F1 (0–1 scale)."""
    return float(pp) / 100.0


def _macro_f1_by_seed(summary: dict[str, Any]) -> dict[int, float]:
    out: dict[int, float] = {}
    for row in summary.get("per_seed") or []:
        sid = int(row["seed"])
        out[sid] = float(row.get("macro_f1", 0.0))
    return out


def _load_condition_summaries(conditions_root: Path) -> dict[str, dict[str, Any]]:
    by_name: dict[str, dict[str, Any]] = {}
    if not conditions_root.is_dir():
        return by_name
    for child in sorted(conditions_root.iterdir()):
        if not child.is_dir():
            continue
        payload = _read_json(child / "summary.json")
        if isinstance(payload, dict):
            by_name[child.name] = payload
    return by_name


def _default_pairs() -> list[tuple[str, str, str]]:
    """(high, baseline, experiment key for threshold_pp)."""
    return [
        ("E3", "E2", "rq2_threshold_pp"),
        ("E3", "E0", "rq1_threshold_pp"),
    ]


def _resolve_pairs(cfg: dict[str, Any]) -> list[tuple[str, str, str]]:
    raw = (cfg.get("stats") or {}).get("pairs")
    if not raw:
        pairs: list[tuple[str, str, str]] = []
        for hi, lo, key in _default_pairs():
            pairs.append((hi, lo, key))
        return pairs
    out: list[tuple[str, str, str]] = []
    for item in raw:
        if isinstance(item, list | tuple) and len(item) >= 2:
            hi, lo = str(item[0]), str(item[1])
            key = str(item[2]) if len(item) >= 3 else "rq2_threshold_pp"
            out.append((hi, lo, key))
        elif isinstance(item, dict):
            hi = str(item.get("high") or item.get("condition_a") or "")
            lo = str(item.get("baseline") or item.get("condition_b") or "")
            key = str(item.get("threshold_key") or "rq2_threshold_pp")
            if hi and lo:
                out.append((hi, lo, key))
    return out or [(hi, lo, key) for hi, lo, key in _default_pairs()]


def _paired_comparison(
    hi: str,
    lo: str,
    threshold_key: str,
    by_cond: dict[str, dict[str, Any]],
    experiment: dict[str, Any],
) -> dict[str, Any]:
    sh = by_cond.get(hi)
    sl = by_cond.get(lo)
    base: dict[str, Any] = {
        "high": hi,
        "baseline": lo,
        "threshold_key": threshold_key,
    }
    if sh is None or sl is None:
        return {
            **base,
            "status": "skipped",
            "reason": "missing_condition_summary",
            "present": sorted(by_cond.keys()),
        }
    fh = _macro_f1_by_seed(sh)
    fl = _macro_f1_by_seed(sl)
    common = sorted(set(fh) & set(fl))
    if len(common) < 1:
        return {
            **base,
            "status": "skipped",
            "reason": "no_overlapping_seeds",
            "seeds_high": sorted(fh.keys()),
            "seeds_baseline": sorted(fl.keys()),
        }
    a = [fh[s] for s in common]
    b = [fl[s] for s in common]
    pp = float(experiment.get(threshold_key, 5.0 if "rq1" in threshold_key else 2.0))
    delta_threshold = _pp_to_unit_delta(pp)
    eff = paired_effect_summary(a, b, delta_threshold)
    wilcox = wilcoxon_descriptive(a, b)
    return {
        **base,
        "status": "ok",
        "seeds_paired": common,
        "threshold_pp": pp,
        "threshold_f1_delta": delta_threshold,
        "effect": {k: v for k, v in eff.items() if k != "diffs"},
        "diffs": eff.get("diffs"),
        "wilcoxon": wilcox,
    }


def _csv_rows_single(summary: dict[str, Any], condition_label: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for row in summary.get("per_seed") or []:
        seed = int(row["seed"])
        auroc = row.get("auroc_ovr_macro")
        rows.append(
            {
                "condition": condition_label,
                "seed": seed,
                "macro_f1": float(row.get("macro_f1", 0.0)),
                "accuracy": float(row.get("accuracy", 0.0)),
                "balanced_accuracy": float(row.get("balanced_accuracy", 0.0)),
                "auroc_ovr_macro": "" if auroc is None else float(auroc),
            }
        )
    return rows


def _csv_rows_multi(by_cond: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for cond_name, summary in sorted(by_cond.items()):
        rows.extend(_csv_rows_single(summary, cond_name))
    return rows


def run_stats_stage(cfg: dict[str, Any]) -> dict[str, Any]:
    """Write ``outputs/results.csv`` and ``outputs/stats.json`` from eval summaries."""
    st = cfg.get("stats", {})
    output_root = Path(cfg.get("paths", {}).get("output_root", "outputs"))
    eval_path = output_root / "eval" / "summary.json"
    conditions_root = output_root / "eval" / "conditions"
    csv_path = output_root / "results.csv"
    stats_path = output_root / "stats.json"

    if st.get("dry_run", False):
        return {
            "dry_run": True,
            "results_csv": csv_path.as_posix(),
            "stats_json": stats_path.as_posix(),
        }

    single = _read_json(eval_path)
    by_cond = _load_condition_summaries(conditions_root)

    if single is None and not by_cond:
        raise FileNotFoundError(
            "No eval summaries found. Expected "
            f"`{eval_path}` or `{conditions_root}/<CONDITION>/summary.json`. "
            "Run `make evaluate` (and per-condition runs when wired)."
        )

    exp = cfg.get("experiment", {})
    primary = str(st.get("primary_condition") or "aggregate")

    if by_cond:
        csv_rows = _csv_rows_multi(by_cond)
    elif single is not None:
        csv_rows = _csv_rows_single(single, primary)
    else:
        csv_rows = []

    comparisons: list[dict[str, Any]] = []
    if len(by_cond) >= 2:
        for hi, lo, tkey in _resolve_pairs(cfg):
            comparisons.append(_paired_comparison(hi, lo, tkey, by_cond, exp))
    elif len(by_cond) == 1:
        comparisons.append(
            {
                "status": "skipped",
                "reason": "paired_tests_need_two_or_more_condition_summaries",
                "present": sorted(by_cond.keys()),
            }
        )
    elif single is not None:
        comparisons.append(
            {
                "status": "skipped",
                "reason": (
                    "multi_condition_summaries_missing_under_eval/conditions; "
                    "paired contrasts require outputs/eval/conditions/<E#>/summary.json "
                    "for each condition."
                ),
            }
        )

    payload: dict[str, Any] = {
        "eval_summary_path": eval_path.as_posix() if single is not None else None,
        "conditions_loaded": sorted(by_cond.keys()),
        "aggregate": None if by_cond else (single or {}).get("aggregate"),
        "condition_aggregates": {
            name: summary.get("aggregate") for name, summary in sorted(by_cond.items())
        },
        "comparisons": comparisons,
        "note": (
            "Threshold keys reference experiment.*_threshold_pp (percentage points); "
            "paired deltas use macro-F1 on 0–1 scale."
        ),
    }

    fieldnames = [
        "condition",
        "seed",
        "macro_f1",
        "accuracy",
        "balanced_accuracy",
        "auroc_ovr_macro",
    ]

    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in sorted(csv_rows, key=lambda r: (str(r["condition"]), int(r["seed"]))):
            writer.writerow(row)

    stats_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")

    return {
        "dry_run": False,
        "results_csv": csv_path.as_posix(),
        "stats_json": stats_path.as_posix(),
        "n_csv_rows": len(csv_rows),
        "n_comparisons": len(comparisons),
        "conditions": sorted(by_cond.keys()),
    }
