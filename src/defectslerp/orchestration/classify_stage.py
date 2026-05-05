"""Train/evaluate the bottle ResNet-18 classifier on MVTec splits (Tier-0 evaluation path)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from defectslerp.augmentation.metadata import read_jsonl
from defectslerp.classifier.dataset import BottleImageDataset, labeled_items_from_split_branch
from defectslerp.classifier.model import build_resnet18
from defectslerp.classifier.train import evaluate_classifier, train_classifier
from defectslerp.data.fewshot import load_split_json
from defectslerp.data.mvtec import CLASS_NAMES
from defectslerp.orchestration.lora_stage import select_device, split_path_for_seed

CONDITION_SYNTHETIC_MODE = {
    "E0": None,
    "E1": None,
    "E2": "vae_only",
    "E3": "diffusion",
    "E4": "diffusion",
}


def _json_ready(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _json_ready(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [_json_ready(x) for x in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, float | np.floating):
        return float(obj)
    if isinstance(obj, int | np.integer):
        return int(obj)
    return obj


def active_condition(cfg: dict[str, Any]) -> str | None:
    """Resolve the active experiment condition, if this is a condition-specific run."""
    clf_cfg = cfg.get("classifier", {})
    exp_cfg = cfg.get("experiment", {})
    raw = clf_cfg.get("condition") or exp_cfg.get("active_condition")
    return str(raw).upper() if raw else None


def classify_output_dir(cfg: dict[str, Any], seed: int) -> Path:
    output_root = Path(cfg.get("paths", {}).get("output_root", "outputs"))
    cond = active_condition(cfg)
    if cond:
        return output_root / "classify" / "conditions" / cond / f"seed_{seed}"
    return output_root / "classify" / f"seed_{seed}"


def synthetic_items_for_condition(cfg: dict[str, Any], condition: str, seed: int) -> list[tuple[Path, int]]:
    """Load accepted synthetic samples for E2/E3-style classifier augmentation."""
    mode = CONDITION_SYNTHETIC_MODE.get(condition)
    if mode is None:
        return []
    output_root = Path(cfg.get("paths", {}).get("output_root", "outputs"))
    manifest = output_root / "filter" / f"seed_{seed}" / mode / "filtered.jsonl"
    if not manifest.is_file():
        raise FileNotFoundError(
            f"Missing filtered synthetic manifest for {condition}: {manifest}. "
            f"Run generate/filter with interpolation.mode={mode} for seed {seed}."
        )

    clf_cfg = cfg.get("classifier", {})
    per_class_limit_raw = clf_cfg.get("synthetic_per_class")
    per_class_limit = int(per_class_limit_raw) if per_class_limit_raw is not None else 20
    counts: dict[str, int] = {}
    rows: list[tuple[Path, int]] = []
    for record in read_jsonl(manifest):
        if not record.get("filter_pass", False):
            continue
        defect_class = str(record.get("defect_class", ""))
        if defect_class not in CLASS_NAMES or defect_class == "good":
            continue
        if counts.get(defect_class, 0) >= per_class_limit:
            continue
        output_path = Path(str(record["output_path"]))
        if not output_path.is_file():
            continue
        rows.append((output_path, CLASS_NAMES.index(defect_class)))
        counts[defect_class] = counts.get(defect_class, 0) + 1
    return rows


def run_classify_stage(cfg: dict[str, Any]) -> dict[str, Any]:
    """Train ResNet-18 on train split; early-stop on val macro-F1; evaluate on test."""
    seed = int(cfg.get("seed", 42))
    clf_cfg = cfg.get("classifier", {})
    data_cfg = cfg.get("data", {})
    condition = active_condition(cfg)
    out_dir = classify_output_dir(cfg, seed)
    split_path = split_path_for_seed(cfg, seed)

    if not split_path.exists():
        raise FileNotFoundError(f"Split file missing: {split_path}. Run `make data` first.")

    split = load_split_json(split_path)
    train_items = labeled_items_from_split_branch(split["train"])
    synthetic_items = synthetic_items_for_condition(cfg, condition, seed) if condition else []
    train_items = [*train_items, *synthetic_items]
    val_items = labeled_items_from_split_branch(split["val"])
    test_items = labeled_items_from_split_branch(split["test"])

    resolution = int(data_cfg.get("resolution_classifier", 224))
    batch_size = int(clf_cfg.get("batch_size", 16))
    num_workers = int(clf_cfg.get("num_workers", 0))

    if clf_cfg.get("dry_run", False):
        return {
            "seed": seed,
            "condition": condition,
            "dry_run": True,
            "train_n": len(train_items),
            "synthetic_train_n": len(synthetic_items),
            "val_n": len(val_items),
            "test_n": len(test_items),
            "out_dir": out_dir.as_posix(),
        }

    if not train_items or not val_items or not test_items:
        raise ValueError("Train, val, and test splits must each contain at least one labeled image.")

    train_loader = torch.utils.data.DataLoader(
        BottleImageDataset(train_items, resolution),
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    val_loader = torch.utils.data.DataLoader(
        BottleImageDataset(val_items, resolution),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    test_loader = torch.utils.data.DataLoader(
        BottleImageDataset(test_items, resolution),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    device = select_device(torch, clf_cfg.get("device", "auto"))
    model = build_resnet18(
        num_classes=len(CLASS_NAMES),
        pretrained=True,
        dropout=float(clf_cfg.get("dropout", 0.5)),
    )

    train_result = train_classifier(
        model,
        train_loader,
        val_loader,
        epochs=int(clf_cfg.get("epochs", 50)),
        lr_head=float(clf_cfg.get("lr_head", 1e-2)),
        lr_backbone=float(clf_cfg.get("lr_backbone", 1e-3)),
        weight_decay=float(clf_cfg.get("weight_decay", 5e-4)),
        label_smoothing=float(clf_cfg.get("label_smoothing", 0.1)),
        early_stop_patience=int(clf_cfg.get("early_stop_patience", 10)),
        device=device,
    )

    test_metrics = evaluate_classifier(model, test_loader, list(CLASS_NAMES), device=device)

    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / "best.pt"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "class_names": list(CLASS_NAMES),
            "seed": seed,
            "resolution": resolution,
            "train_result": train_result,
        },
        ckpt_path,
    )

    payload = {
        "seed": seed,
        "condition": condition,
        "split_path": split_path.as_posix(),
        "checkpoint": ckpt_path.as_posix(),
        "synthetic_train_n": len(synthetic_items),
        "train_result": train_result,
        "test_metrics": test_metrics,
    }
    (out_dir / "metrics.json").write_text(json.dumps(_json_ready(payload), indent=2), encoding="utf-8")

    return {
        "seed": seed,
        "condition": condition,
        "dry_run": False,
        "out_dir": out_dir.as_posix(),
        "checkpoint": ckpt_path.as_posix(),
        "epochs_trained": train_result["epochs_trained"],
        "best_val_macro_f1": train_result["best_val_macro_f1"],
        "test_accuracy": test_metrics["accuracy"],
        "test_macro_f1": test_metrics["macro_f1"],
    }
