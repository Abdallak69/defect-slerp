from pathlib import Path

import pytest

from defectslerp.data.fewshot import (
    build_few_shot_split,
    load_split_json,
    save_split_json,
    verify_no_leakage,
    within_class_pairs,
)


def _paths(prefix: str, count: int) -> list[Path]:
    return [Path(prefix) / f"{idx:03d}.png" for idx in range(count)]


def test_build_few_shot_split_counts_and_disjointness() -> None:
    files = {
        "train_good": _paths("train/good", 20),
        "test_good": _paths("test/good", 4),
        "test_broken_large": _paths("test/broken_large", 10),
        "test_broken_small": _paths("test/broken_small", 10),
        "test_contamination": _paths("test/contamination", 10),
    }

    split = build_few_shot_split(files, k=5, seed=42, val_per_class=3)

    assert set(split) == {"train", "val", "test"}
    assert all(len(paths) == 5 for paths in split["train"].values())
    assert all(len(paths) == 3 for paths in split["val"].values())
    assert len(split["test"]["good"]) == 4
    assert all(str(path).startswith("test/good") for path in split["test"]["good"])
    verify_no_leakage(split)


def test_verify_no_leakage_raises_on_duplicate() -> None:
    duplicate = Path("same.png")
    split = {
        "train": {"good": [duplicate]},
        "val": {"good": []},
        "test": {"good": [duplicate]},
    }

    with pytest.raises(AssertionError):
        verify_no_leakage(split)


def test_verify_no_leakage_catches_relative_and_absolute_duplicates(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    img = tmp_path / "same.png"
    img.write_bytes(b"x")
    monkeypatch.chdir(tmp_path)

    split = {
        "train": {"good": [Path("same.png")]},
        "val": {"good": []},
        "test": {"good": []},
    }
    extra = {"external": [img.resolve()]}

    with pytest.raises(AssertionError, match="Leakage"):
        verify_no_leakage(split, extra_groups=extra)


def test_within_class_pairs_count() -> None:
    assert len(within_class_pairs(_paths("cls", 5))) == 10


def test_save_and_load_split_json_roundtrip(tmp_path: Path) -> None:
    category_root = tmp_path / "bottle"
    split = {
        "train": {"good": [category_root / "train/good/000.png"]},
        "val": {"good": [category_root / "train/good/001.png"]},
        "test": {"good": [category_root / "test/good/000.png"]},
    }
    out_path = tmp_path / "seed_42.json"

    save_split_json(
        out_path,
        split,
        seed=42,
        k=1,
        val_per_class=1,
        category_root=category_root,
        counts={"train_good": 2, "test_good": 1},
    )

    loaded = load_split_json(out_path)

    assert loaded == split
