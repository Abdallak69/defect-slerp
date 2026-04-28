"""Classification metrics."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray | None,
    class_names: list[str],
) -> dict:
    """Compute the planned multi-class classification metrics."""
    labels = list(range(len(class_names)))
    report = classification_report(
        y_true,
        y_pred,
        labels=labels,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(
            f1_score(y_true, y_pred, average="macro", labels=labels, zero_division=0)
        ),
        "per_class": report,
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }
    if y_proba is not None:
        try:
            metrics["auroc_ovr_macro"] = float(
                roc_auc_score(
                    y_true, y_proba, average="macro", multi_class="ovr", labels=labels
                )
            )
        except ValueError:
            metrics["auroc_ovr_macro"] = None
    return metrics


def aggregate_results(per_seed_results: list[dict]) -> dict:
    """Aggregate metric dictionaries across seeds."""
    macro_f1 = np.array([result["macro_f1"] for result in per_seed_results], dtype=float)
    return {
        "n": int(len(per_seed_results)),
        "macro_f1_mean": float(macro_f1.mean()),
        "macro_f1_std": float(macro_f1.std(ddof=1)) if len(macro_f1) > 1 else 0.0,
        "raw": per_seed_results,
    }
