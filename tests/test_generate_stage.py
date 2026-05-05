import json
from pathlib import Path

import pytest

from defectslerp.interpolation.pipelines import generate_interpolation_grid
from defectslerp.orchestration.generate_stage import (
    resolve_lora_checkpoint,
    run_generate_stage,
    within_class_pairs,
)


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


def test_within_class_pairs_from_minimal_split(tmp_path: Path) -> None:
    category_root = tmp_path / "data" / "bottle"
    category_root.mkdir(parents=True)
    split_path = tmp_path / "data" / "splits" / "bottle" / "seed_42.json"
    split_path.parent.mkdir(parents=True)
    payload = {
        "paths_relative_to": str(category_root),
        "split": {
            "train": {
                "broken_large": ["a.png", "aa.png"],
                "broken_small": ["b.png", "bb.png"],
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

    pairs = within_class_pairs(cfg, max_pairs=10)
    assert len(pairs) == 2
    assert pairs[0][2] == "broken_large"


def test_within_class_pairs_can_cap_per_class(tmp_path: Path) -> None:
    category_root = tmp_path / "data" / "bottle"
    category_root.mkdir(parents=True)
    split_path = tmp_path / "data" / "splits" / "bottle" / "seed_42.json"
    split_path.parent.mkdir(parents=True)
    payload = {
        "paths_relative_to": str(category_root),
        "split": {
            "train": {
                "broken_large": ["a.png", "b.png", "c.png"],
                "broken_small": ["d.png", "e.png", "f.png"],
                "contamination": ["g.png", "h.png", "i.png"],
            }
        },
    }
    split_path.write_text(json.dumps(payload), encoding="utf-8")
    cfg = {
        "paths": {"data_root": str(tmp_path / "data")},
        "data": {"category": "bottle"},
        "diffusion": {"seed": 42},
    }

    pairs = within_class_pairs(cfg, max_pairs=None, max_pairs_per_class=2)
    assert len(pairs) == 6
    classes = [class_name for _a, _b, class_name in pairs]
    assert classes.count("broken_large") == 2
    assert classes.count("broken_small") == 2
    assert classes.count("contamination") == 2


def test_run_generate_stage_vae_only_does_not_require_lora_extra(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import torch

    from defectslerp.orchestration import generate_stage

    category_root = tmp_path / "data" / "bottle"
    category_root.mkdir(parents=True)
    split_path = tmp_path / "data" / "splits" / "bottle" / "seed_42.json"
    split_path.parent.mkdir(parents=True)
    payload = {
        "paths_relative_to": str(category_root),
        "split": {
            "train": {
                "broken_large": ["a.png", "b.png"],
                "broken_small": [],
                "contamination": [],
            }
        },
    }
    split_path.write_text(json.dumps(payload), encoding="utf-8")

    class DummyVAE:
        def to(self, _device: str) -> None:
            return None

        def eval(self) -> None:
            return None

    class DummyAutoencoderKL:
        @classmethod
        def from_pretrained(cls, *_args: object, **_kwargs: object) -> DummyVAE:
            return DummyVAE()

    monkeypatch.setattr(
        generate_stage,
        "require_diffusion_dependencies",
        lambda: pytest.fail("VAE-only generation should not require LoRA/diffusion extras"),
    )
    monkeypatch.setattr(
        generate_stage,
        "require_vae_dependencies",
        lambda: {"torch": torch, "AutoencoderKL": DummyAutoencoderKL},
    )
    monkeypatch.setattr(generate_stage, "generate_interpolation_grid", lambda *_args, **_kwargs: None)

    cfg = {
        "paths": {"data_root": str(tmp_path / "data"), "output_root": str(tmp_path / "outputs")},
        "data": {"category": "bottle", "resolution_diffusion": 64},
        "diffusion": {"seed": 42, "device": "cpu", "precision": "fp32", "base_model": "dummy"},
        "interpolation": {"mode": "vae_only", "alphas": [0.5]},
        "generate": {"max_pairs": 1, "dry_run": False},
    }

    summary = run_generate_stage(cfg)

    assert summary["mode"] == "vae_only"
    assert summary["pairs"] == 1


def test_generate_interpolation_grid_unknown_mode(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Unknown pipeline_name"):
        generate_interpolation_grid([], [0.5], "not_a_mode", tmp_path)
