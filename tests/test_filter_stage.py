from pathlib import Path

import pytest
import torch
from PIL import Image

import defectslerp.orchestration.filter_stage as filter_stage
from defectslerp.augmentation.filters import (
    build_patchcore_bank,
    choose_filter,
    filter_by_classifier_confidence,
    filter_by_patchcore_bank,
)
from defectslerp.orchestration.filter_stage import (
    collect_generated_pngs,
    infer_defect_class_from_pair_folder,
    parse_alpha_png,
    parse_pair_folder,
    resolve_generate_output_dir,
    run_filter_stage,
)


def test_parse_pair_folder() -> None:
    parsed = parse_pair_folder("pair_003_a_stem__b_stem")
    assert parsed == (3, "a_stem", "b_stem")
    assert parse_pair_folder("bad") is None
    assert infer_defect_class_from_pair_folder("pair_003_broken_large_a__b") == "broken_large"


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("alpha_0p20.png", 0.2),
        ("alpha_1p00.png", 1.0),
        ("ALPHA_0p35.PNG", 0.35),
    ],
)
def test_parse_alpha_png(name: str, expected: float, tmp_path: Path) -> None:
    path = tmp_path / name
    path.write_bytes(b"")
    assert parse_alpha_png(path) == pytest.approx(expected)


def test_resolve_generate_output_dir() -> None:
    cfg = {
        "paths": {"output_root": "out"},
        "diffusion": {"seed": 99},
        "interpolation": {"mode": "vae_only"},
    }
    assert resolve_generate_output_dir(cfg) == Path("out/generate/seed_99/vae_only")


def test_collect_generated_pngs(tmp_path: Path) -> None:
    (tmp_path / "pair_000_a__b").mkdir()
    (tmp_path / "pair_000_a__b" / "alpha_0p40.png").write_bytes(b"")
    found = collect_generated_pngs(tmp_path)
    assert len(found) == 1


def test_run_filter_stage_dry_run(tmp_path: Path) -> None:
    cfg = {
        "paths": {"output_root": str(tmp_path / "outputs")},
        "diffusion": {"seed": 42},
        "interpolation": {"mode": "diffusion"},
        "filtering": {"dry_run": True},
    }
    gen = tmp_path / "outputs" / "generate" / "seed_42" / "diffusion"
    gen.mkdir(parents=True)
    (gen / "pair_000_x__y").mkdir()
    (gen / "pair_000_x__y" / "alpha_0p20.png").write_bytes(b"")

    result = run_filter_stage(cfg)
    assert result["dry_run"] is True
    assert result["images_found"] == 1


def test_run_filter_stage_records_cpu_filter_route(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    out = tmp_path / "outputs"
    gen = out / "generate" / "seed_42" / "vae_only" / "pair_000_broken_large_a__b"
    _png(gen / "alpha_0p20.png", (250, 250, 250))
    _png(gen / "alpha_0p40.png", (10, 10, 10))

    monkeypatch.setattr(
        filter_stage,
        "filter_by_clip_score",
        lambda *args, **kwargs: ([True, True], [0.31, 0.30]),
    )
    monkeypatch.setattr(
        filter_stage,
        "_apply_configured_filter",
        lambda _cfg, _images, clip_passes, _seed, _out_base: (
            [clip_passes[0], False],
            "clip_plus_per_seed_kshot",
            {"clip_pass_count": 2, "per_seed_kshot_pass_count": 1},
            None,
        ),
    )
    cfg = {
        "paths": {"output_root": str(out)},
        "diffusion": {"seed": 42},
        "interpolation": {"mode": "vae_only"},
        "filtering": {"device": "cpu"},
    }

    result = run_filter_stage(cfg)

    assert result["pass_count"] == 1
    assert result["filter_route"] == "clip_plus_per_seed_kshot"
    assert (out / "filter" / "seed_42" / "vae_only" / "accepted").is_dir()
    assert (out / "filter" / "seed_42" / "vae_only" / "rejected").is_dir()


def test_choose_filter_branch() -> None:
    assert choose_filter(0.5, 0.30) == "per_seed_kshot"
    assert choose_filter(0.1, 0.30) == "patchcore_bank"


def _png(path: Path, color: tuple[int, int, int]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (16, 16), color=color).save(path)
    return path


def test_patchcore_bank_filters_train_good_only(tmp_path: Path) -> None:
    good = [_png(tmp_path / "good" / f"{idx}.png", (10 + idx, 10, 10)) for idx in range(3)]
    defect = _png(tmp_path / "defect.png", (250, 250, 250))
    bank = build_patchcore_bank(good, tmp_path / "bank.npz", {"resolution": 16})

    passes = filter_by_patchcore_bank([good[0], defect], bank, lower_percentile=95.0)
    assert passes == [False, True]


def test_filter_by_classifier_confidence_with_module(tmp_path: Path) -> None:
    image = _png(tmp_path / "x.png", (50, 50, 50))

    class AlwaysDefect(torch.nn.Module):
        def forward(self, batch: torch.Tensor) -> torch.Tensor:
            return torch.tensor([[0.0, 5.0]]).repeat(batch.shape[0], 1)

    result = filter_by_classifier_confidence([image], AlwaysDefect(), threshold=0.5)
    assert result == [True]
