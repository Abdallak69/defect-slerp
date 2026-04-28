"""Small-n statistical reporting helpers."""

from __future__ import annotations

import math

import numpy as np


def paired_effect_summary(a: list[float], b: list[float], threshold_pp: float) -> dict[str, float | bool | list[float]]:
    """Summarize paired differences using the v1.1 small-n criteria."""
    if len(a) != len(b):
        raise ValueError("Paired lists must have equal length.")
    if not a:
        raise ValueError("At least one paired observation is required.")

    diffs = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    mean_diff = float(diffs.mean())
    std_diff = float(diffs.std(ddof=1)) if len(diffs) > 1 else 0.0
    cohens_d = float(mean_diff / std_diff) if std_diff > 0 else math.inf
    sign_consistent = bool(np.all(diffs > 0) or np.all(diffs < 0))

    return {
        "diffs": diffs.tolist(),
        "mean_diff": mean_diff,
        "std_diff": std_diff,
        "cohens_d": cohens_d,
        "sign_consistent": sign_consistent,
        "threshold_met": bool(abs(mean_diff) >= threshold_pp),
        "supported": bool(mean_diff >= threshold_pp and np.all(diffs > 0)),
    }


def wilcoxon_descriptive(a: list[float], b: list[float]) -> dict[str, float | None]:
    """Return a descriptive Wilcoxon result when scipy is available."""
    try:
        from scipy.stats import wilcoxon
    except ImportError:
        return {"statistic": None, "pvalue": None}

    result = wilcoxon(a, b, zero_method="wilcox", alternative="two-sided")
    return {"statistic": float(result.statistic), "pvalue": float(result.pvalue)}
