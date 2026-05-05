import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from defectslerp.eval.quality import compute_clip_similarity
from defectslerp.orchestration.quality_stage import (
    resolve_quality_mode,
    resolve_quality_output_dir,
    resolve_quality_seed,
    run_quality_stage,
)


def _png(path: Path, color: tuple[int, int, int]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (8, 8), color=color).save(path)
    return path


def _write_split(root: Path, data_root: Path, seed: int = 42) -> None:
    category_root = root / "mvtec" / "bottle"
    real = [
        _png(category_root / "test" / "broken_large" / "000.png", (255, 0, 0)),
        _png(category_root / "test" / "broken_large" / "001.png", (240, 0, 0)),
        _png(category_root / "test" / "broken_small" / "000.png", (0, 255, 0)),
        _png(category_root / "test" / "broken_small" / "001.png", (0, 240, 0)),
        _png(category_root / "test" / "contamination" / "000.png", (0, 0, 255)),
    ]
    rel = [p.relative_to(category_root).as_posix() for p in real]
    split = {
        "seed": seed,
        "paths_relative_to": category_root.as_posix(),
        "split": {
            "train": {
                "broken_large": rel[0:2],
                "broken_small": rel[2:4],
                "contamination": rel[4:5],
                "good": [],
            },
            "val": {},
            "test": {},
        },
    }
    split_path = data_root / "splits" / "bottle" / f"seed_{seed}.json"
    split_path.parent.mkdir(parents=True, exist_ok=True)
    split_path.write_text(json.dumps(split), encoding="utf-8")


def test_compute_clip_similarity_empty() -> None:
    sims = compute_clip_similarity([], ["a defective bottle"])
    assert sims.shape == (0, 1)


def test_resolve_quality_defaults(tmp_path: Path) -> None:
    cfg = {
        "paths": {"output_root": str(tmp_path / "outputs")},
        "diffusion": {"seed": 123},
        "interpolation": {"mode": "vae_only"},
    }
    assert resolve_quality_seed(cfg) == 123
    assert resolve_quality_mode(cfg) == "vae_only"
    assert resolve_quality_output_dir(cfg) == tmp_path / "outputs" / "quality" / "seed_123" / "vae_only"


def test_run_quality_stage_dry_run(tmp_path: Path) -> None:
    data_root = tmp_path / "data"
    _write_split(tmp_path, data_root)
    synth = tmp_path / "outputs" / "filter" / "seed_42" / "diffusion" / "accepted"
    _png(synth / "pair_000_a__b" / "alpha_0p20.png", (10, 10, 10))

    cfg = {
        "paths": {"data_root": str(data_root), "output_root": str(tmp_path / "outputs")},
        "diffusion": {"seed": 42},
        "interpolation": {"mode": "diffusion"},
        "quality": {"dry_run": True},
        "data": {"category": "bottle"},
    }
    result = run_quality_stage(cfg)
    assert result["dry_run"] is True
    assert result["real_images_found"] == 5
    assert result["synthetic_images_found"] == 1
    assert not (tmp_path / "outputs" / "quality" / "seed_42" / "diffusion").exists()


def test_run_quality_stage_writes_metrics(tmp_path: Path, monkeypatch) -> None:
    data_root = tmp_path / "data"
    _write_split(tmp_path, data_root)
    synth = tmp_path / "outputs" / "filter" / "seed_42" / "diffusion" / "accepted"
    _png(synth / "pair_000_a__b" / "alpha_0p20.png", (10, 10, 10))
    _png(synth / "pair_000_a__b" / "alpha_0p40.png", (20, 20, 20))

    import defectslerp.orchestration.quality_stage as qs

    def fake_fid(
        real_dir: Path,
        synth_dir: Path,
        mode: str = "clean",
        device: str = "cpu",
        num_workers: int = 0,
    ) -> float:
        return 6.0 if synth_dir.name == "synthetic_defects" else 5.0

    def fake_kid(
        real_dir: Path,
        synth_dir: Path,
        device: str = "cpu",
        mode: str = "clean",
        num_workers: int = 0,
    ) -> float:
        return 0.02 if synth_dir.name == "synthetic_defects" else 0.01

    def fake_clip_similarity(*args, **kwargs) -> np.ndarray:
        return np.asarray([[0.30], [0.35]], dtype=np.float32)

    monkeypatch.setattr(qs, "compute_fid", fake_fid)
    monkeypatch.setattr(qs, "compute_kid", fake_kid)
    monkeypatch.setattr(qs, "compute_clip_similarity", fake_clip_similarity)

    cfg = {
        "paths": {"data_root": str(data_root), "output_root": str(tmp_path / "outputs")},
        "diffusion": {"seed": 42},
        "interpolation": {"mode": "diffusion"},
        "quality": {"dry_run": False, "device": "cpu"},
        "data": {"category": "bottle"},
    }
    result = run_quality_stage(cfg)
    assert result["dry_run"] is False
    assert result["rq3_supported"] is True

    metrics_path = Path(result["metrics_path"])
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert metrics["fid"]["real_synthetic"] == 6.0
    assert metrics["fid"]["real_real_floor"] == 5.0
    assert metrics["clip"]["mean"] == pytest.approx(
        float(np.asarray([0.30, 0.35], dtype=np.float32).mean())
    )
    assert (tmp_path / "outputs" / "quality" / "summary.json").is_file()
