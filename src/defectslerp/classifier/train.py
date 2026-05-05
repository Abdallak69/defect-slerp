"""Classifier training and evaluation."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn.functional as functional

from defectslerp.data.mvtec import CLASS_NAMES
from defectslerp.eval.metrics import compute_classification_metrics


def train_classifier(
    model: Any,
    train_loader: Any,
    val_loader: Any,
    epochs: int = 50,
    lr_head: float = 1e-2,
    lr_backbone: float = 1e-3,
    weight_decay: float = 5e-4,
    label_smoothing: float = 0.1,
    early_stop_patience: int = 10,
    device: str = "cuda",
) -> dict[str, Any]:
    """Train with AdamW backbone/head groups; early-stop on validation macro-F1."""
    model = model.to(device)
    backbone_params = [p for n, p in model.named_parameters() if not n.startswith("fc.")]
    head_params = list(model.fc.parameters())
    optimiser = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": lr_backbone},
            {"params": head_params, "lr": lr_head},
        ],
        weight_decay=weight_decay,
    )
    criterion = torch.nn.CrossEntropyLoss(label_smoothing=label_smoothing)

    best_f1 = -1.0
    best_state: dict[str, Any] | None = None
    patience_left = early_stop_patience
    history: list[dict[str, float]] = []

    for epoch in range(epochs):
        model.train()
        running = 0.0
        n_seen = 0
        for batch_x, batch_y in train_loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)
            optimiser.zero_grad(set_to_none=True)
            logits = model(batch_x)
            loss = criterion(logits, batch_y)
            loss.backward()
            optimiser.step()
            running += float(loss.detach().cpu()) * batch_x.shape[0]
            n_seen += batch_x.shape[0]
        train_loss = running / max(n_seen, 1)

        val_metrics = evaluate_classifier_batch(
            model,
            val_loader,
            class_names=list(CLASS_NAMES),
            device=device,
        )
        macro_f1 = float(val_metrics["macro_f1"])
        history.append(
            {
                "epoch": float(epoch),
                "train_loss": train_loss,
                "val_macro_f1": macro_f1,
                "val_accuracy": float(val_metrics["accuracy"]),
            }
        )

        if macro_f1 > best_f1 + 1e-6:
            best_f1 = macro_f1
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_left = early_stop_patience
        else:
            patience_left -= 1
            if patience_left <= 0:
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    return {
        "best_val_macro_f1": best_f1,
        "epochs_trained": len(history),
        "history": history,
    }


def evaluate_classifier_batch(
    model: Any,
    loader: Any,
    class_names: list[str],
    device: str = "cuda",
) -> dict[str, Any]:
    """Accumulate predictions and return scalar metrics from ``compute_classification_metrics``."""
    model.eval()
    ys: list[int] = []
    preds: list[int] = []
    probs_list: list[np.ndarray] = []

    with torch.no_grad():
        for batch_x, batch_y in loader:
            batch_x = batch_x.to(device)
            logits = model(batch_x)
            proba = functional.softmax(logits, dim=-1).cpu().numpy()
            pred = logits.argmax(dim=-1).cpu().numpy()
            ys.extend(batch_y.detach().cpu().numpy().tolist())
            preds.extend(pred.tolist())
            probs_list.append(proba)

    y_true = np.array(ys, dtype=int)
    y_pred = np.array(preds, dtype=int)
    y_proba = np.concatenate(probs_list, axis=0) if probs_list else None

    quick = compute_classification_metrics(y_true, y_pred, y_proba, class_names)
    return {
        "accuracy": quick["accuracy"],
        "balanced_accuracy": quick["balanced_accuracy"],
        "macro_f1": quick["macro_f1"],
    }


def evaluate_classifier(model: Any, test_loader: Any, class_names: list[str], device: str = "cuda") -> dict:
    """Evaluate on a held-out loader and return full sklearn-backed metrics."""
    model.eval()
    ys: list[int] = []
    preds: list[int] = []
    probs_list: list[np.ndarray] = []

    with torch.no_grad():
        for batch_x, batch_y in test_loader:
            batch_x = batch_x.to(device)
            logits = model(batch_x)
            proba = functional.softmax(logits, dim=-1).cpu().numpy()
            pred = logits.argmax(dim=-1).cpu().numpy()
            ys.extend(batch_y.detach().cpu().numpy().tolist())
            preds.extend(pred.tolist())
            probs_list.append(proba)

    y_true = np.array(ys, dtype=int)
    y_pred = np.array(preds, dtype=int)
    y_proba = np.concatenate(probs_list, axis=0)

    return compute_classification_metrics(y_true, y_pred, y_proba, class_names)


def run_seed(condition_id: str, seed: int, config: dict) -> dict:
    """Run one condition/seed classifier experiment."""
    from defectslerp.orchestration.classify_stage import run_classify_stage

    cfg = dict(config)
    cfg["seed"] = int(seed)
    exp = dict(cfg.get("experiment", {}))
    exp["active_condition"] = condition_id
    cfg["experiment"] = exp
    return run_classify_stage(cfg)
