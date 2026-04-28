import json
from pathlib import Path

import pytest

from defectslerp.interpolation.pipelines import generate_interpolation_grid
from defectslerp.orchestration.generate_stage import cross_class_pairs, resolve_lora_checkpoint


def test_resolve_lora_checkpoint_prefers_explicit(tmp_path: Path) -> None:
    explicit = tmp_path / "custom" / "adapter"
    explicit.mkdir(parents=True)
    cfg = {"generate": {"lora_checkpoint": str(explicit)}, "paths": {"output_root": str(tmp_path / "out")}}

    assert resolve_lora_checkpoint(cfg) == explicit


def test_resolve_lora_checkpoint_latest_step(tmp_path: Path) -> None:
    base = tmp_path / "out" / "lora" / "seed_42"
    (base / "step_000001").mkdir(parents=True)
    (base / "step_000010").mkdir(parents=True)
    cfg = {"paths": {"output_root": str(tmp_path / "out")}, "diffusion": {"seed": 42}}

    assert resolve_lora_checkpoint(cfg).name == "step_000010"


def test_cross_class_pairs_from_minimal_split(tmp_path: Path) -> None:
    category_root = tmp_path / "data" / "bottle"
    category_root.mkdir(parents=True)
    split_path = tmp_path / "data" / "splits" / "bottle" / "seed_42.json"
    split_path.parent.mkdir(parents=True)
    payload = {
        "paths_relative_to": str(category_root),
        "split": {
            "train": {
                "broken_large": ["a.png"],
                "broken_small": ["b.png"],
                "contamination": ["c.png"],
            }
        },
    }
    split_path.write_text(json.dumps(payload), encoding="utf-8")

    cfg = {
        "paths": {"data_root": str(tmp_path / "data")},
        "data": {"category": "bottle"},
        "diffusion": {"seed": 42},
    }

    pairs = cross_class_pairs(cfg, max_pairs=10)
    assert len(pairs) == 3
    assert pairs[0][2] == "broken_large"


def test_generate_interpolation_grid_unknown_mode(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Unknown pipeline_name"):
        generate_interpolation_grid([], [0.5], "not_a_mode", tmp_path)
