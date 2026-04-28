from pathlib import Path

import pytest

from defectslerp.augmentation.filters import choose_filter
from defectslerp.orchestration.filter_stage import (
    collect_generated_pngs,
    parse_alpha_png,
    parse_pair_folder,
    resolve_generate_output_dir,
    run_filter_stage,
)


def test_parse_pair_folder() -> None:
    parsed = parse_pair_folder("pair_003_a_stem__b_stem")
    assert parsed == (3, "a_stem", "b_stem")
    assert parse_pair_folder("bad") is None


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


def test_choose_filter_branch() -> None:
    assert choose_filter(0.5, 0.30) == "per_seed_kshot"
    assert choose_filter(0.1, 0.30) == "patchcore_bank"
