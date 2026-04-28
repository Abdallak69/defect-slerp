"""Figure-building entrypoints for the paper."""

from __future__ import annotations

import csv
import statistics
from pathlib import Path
from typing import Any


def build_qualitative_grid(
    pairs: list[tuple[Path, Path]],
    alphas: list[float],
    out_path: Path,
    pipeline_outputs: dict[str, list[Path]],
) -> None:
    """Build the F1/F3 qualitative interpolation grid."""
    raise NotImplementedError("Implement with PIL or matplotlib.")


def build_macro_f1_chart(
    results_csv: Path,
    out_path: Path,
    *,
    title: str | None = None,
) -> dict[str, Any]:
    """Bar chart of mean test macro-F1 per experimental condition from ``results.csv``."""
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise RuntimeError(
            "matplotlib is required for figures (install eval extras: pip install -e '.[eval]')."
        ) from exc

    rows: list[dict[str, str]] = []
    with results_csv.open(encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            rows.append(dict(row))

    if not rows:
        raise ValueError(f"No data rows in {results_csv}")

    by_cond: dict[str, list[float]] = {}
    for row in rows:
        cond = str(row.get("condition", "")).strip() or "unknown"
        mf = float(row["macro_f1"])
        by_cond.setdefault(cond, []).append(mf)

    labels = sorted(by_cond.keys())
    means = [statistics.mean(by_cond[k]) for k in labels]
    stds = [
        statistics.stdev(by_cond[k]) if len(by_cond[k]) > 1 else 0.0 for k in labels
    ]

    fig_w = max(5.0, len(labels) * 1.1)
    fig, ax = plt.subplots(figsize=(fig_w, 3.8))
    x = range(len(labels))
    ax.bar(list(x), means, yerr=stds, capsize=4, color="steelblue", ecolor="gray", alpha=0.9)
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels, rotation=15, ha="right")
    ax.set_ylim(0.0, 1.0)
    ax.set_ylabel("Mean macro-F1 (± s.d. across seeds)")
    ax.set_title(title or "Classifier macro-F1 by condition")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)

    return {
        "conditions": labels,
        "mean_macro_f1": means,
        "std_macro_f1": stds,
        "n_rows_csv": len(rows),
        "out_path": out_path.as_posix(),
    }


def build_per_class_heatmap(results_csv: Path, out_path: Path) -> None:
    """Build the optional F5 per-class heatmap."""
    raise NotImplementedError("Implement with matplotlib/seaborn.")
