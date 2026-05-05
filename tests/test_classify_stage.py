import json
from pathlib import Path

import pytest
import torch
from PIL import Image

from defectslerp.classifier.dataset import BottleImageDataset, labeled_items_from_split_branch
from defectslerp.classifier.model import build_resnet18
from defectslerp.orchestration.classify_stage import (
    classify_output_dir,
    run_classify_stage,
    synthetic_items_for_condition,
)


def test_build_resnet18_forward_cpu() -> None:
    model = build_resnet18(num_classes=4, pretrained=False, dropout=0.1)
    x = torch.randn(2, 3, 224, 224)
    logits = model(x)
    assert logits.shape == (2, 4)


def test_labeled_items_from_split_branch_orders_by_class() -> None:
    base = Path("/tmp")
    branch = {
        "good": [base / "g.png"],
        "broken_large": [base / "bl.png"],
        "broken_small": [base / "bs.png"],
        "contamination": [base / "c.png"],
    }
    rows = labeled_items_from_split_branch(branch)
    labels = [r[1] for r in rows]
    assert labels == [0, 1, 2, 3]


def test_run_classify_stage_dry_run(tmp_path: Path) -> None:
    category_root = tmp_path / "data" / "bottle"
    category_root.mkdir(parents=True)
    split_path = tmp_path / "data" / "splits" / "bottle" / "seed_7.json"
    split_path.parent.mkdir(parents=True)

    for name in ["a.png", "b.png", "c.png", "d.png"]:
        (category_root / name).write_bytes(b"\x89PNG\r\n\x1a\n")

    payload = {
        "paths_relative_to": str(category_root),
        "split": {
            "train": {
                "good": ["a.png"],
                "broken_large": ["b.png"],
                "broken_small": ["c.png"],
                "contamination": ["d.png"],
            },
            "val": {
                "good": ["a.png"],
                "broken_large": ["b.png"],
                "broken_small": ["c.png"],
                "contamination": ["d.png"],
            },
            "test": {
                "good": ["a.png"],
                "broken_large": ["b.png"],
                "broken_small": ["c.png"],
                "contamination": ["d.png"],
            },
        },
    }
    split_path.write_text(json.dumps(payload), encoding="utf-8")

    cfg = {
        "seed": 7,
        "paths": {"data_root": str(tmp_path / "data")},
        "data": {"category": "bottle", "resolution_classifier": 224},
        "classifier": {"dry_run": True},
    }

    result = run_classify_stage(cfg)
    assert result["dry_run"] is True
    assert result["train_n"] == 4


def test_condition_synthetic_items_and_output_dir(tmp_path: Path) -> None:
    out = tmp_path / "outputs"
    accepted = out / "filter" / "seed_42" / "vae_only" / "accepted"
    accepted.mkdir(parents=True)
    synth = accepted / "x.png"
    Image.new("RGB", (8, 8)).save(synth)
    manifest = out / "filter" / "seed_42" / "vae_only" / "filtered.jsonl"
    manifest.write_text(
        json.dumps(
            {
                "output_path": synth.as_posix(),
                "defect_class": "broken_large",
                "filter_pass": True,
            }
        )
        + "\n",
        encoding="utf-8",
    )

    cfg = {
        "paths": {"output_root": str(out)},
        "classifier": {"condition": "E2", "synthetic_per_class": 20},
    }
    rows = synthetic_items_for_condition(cfg, "E2", 42)
    assert rows == [(synth, 1)]
    assert classify_output_dir(cfg, 42) == out / "classify" / "conditions" / "E2" / "seed_42"


def test_train_classifier_one_epoch_smoke(tmp_path: Path) -> None:
    pytest.importorskip("torchvision")
    from torch.utils.data import DataLoader

    from defectslerp.classifier.train import train_classifier

    category_root = tmp_path / "data" / "bottle"
    category_root.mkdir(parents=True)
    for i, name in enumerate(["a.png", "b.png", "c.png", "d.png"]):
        Image.new("RGB", (32, 32), color=(i * 40, 10, 10)).save(category_root / name)

    items_train = [(category_root / "a.png", 0), (category_root / "b.png", 1)]
    items_val = [(category_root / "c.png", 2), (category_root / "d.png", 3)]

    train_loader = DataLoader(BottleImageDataset(items_train, 64), batch_size=2, shuffle=False)
    val_loader = DataLoader(BottleImageDataset(items_val, 64), batch_size=2, shuffle=False)

    model = build_resnet18(num_classes=4, pretrained=False, dropout=0.0)
    out = train_classifier(
        model,
        train_loader,
        val_loader,
        epochs=1,
        lr_head=1e-2,
        lr_backbone=1e-4,
        weight_decay=0.0,
        label_smoothing=0.0,
        early_stop_patience=1,
        device="cpu",
    )
    assert out["epochs_trained"] >= 1
    assert "best_val_macro_f1" in out
