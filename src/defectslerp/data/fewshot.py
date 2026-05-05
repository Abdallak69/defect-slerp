"""Few-shot split construction."""

from __future__ import annotations

import json
import random
from pathlib import Path

from defectslerp.data.mvtec import BOTTLE_DEFECT_CLASSES


def build_few_shot_split(
    files: dict[str, list[Path]],
    k: int = 5,
    seed: int = 42,
    val_per_class: int = 3,
) -> dict[str, dict[str, list[Path]]]:
    """Construct reproducible train/val/test splits for bottle classification."""
    rng = random.Random(seed)
    split: dict[str, dict[str, list[Path]]] = {"train": {}, "val": {}, "test": {}}

    good_pool = sorted(files.get("train_good", []))
    needed_good = k + val_per_class
    if len(good_pool) < needed_good:
        raise ValueError(f"Class good has {len(good_pool)} train images, needs at least {needed_good}.")
    rng.shuffle(good_pool)
    split["train"]["good"] = sorted(good_pool[:k])
    split["val"]["good"] = sorted(good_pool[k:needed_good])
    split["test"]["good"] = sorted(files.get("test_good", []))

    for class_name in BOTTLE_DEFECT_CLASSES:
        pool = list(files.get(f"test_{class_name}", []))
        pool = sorted(pool)
        needed = k + val_per_class
        if len(pool) < needed:
            raise ValueError(f"Class {class_name} has {len(pool)} images, needs at least {needed}.")
        rng.shuffle(pool)
        split["train"][class_name] = sorted(pool[:k])
        split["val"][class_name] = sorted(pool[k:needed])
        split["test"][class_name] = sorted(pool[needed:])

    return split


def verify_no_leakage(split: dict[str, dict[str, list[Path]]], extra_groups: dict[str, list[Path]] | None = None) -> None:
    """Assert that split groups and optional extra groups are disjoint."""
    seen: dict[Path, str] = {}
    groups: dict[str, list[Path]] = {}

    for split_name, by_class in split.items():
        for class_name, paths in by_class.items():
            groups[f"{split_name}/{class_name}"] = paths
    if extra_groups:
        groups.update(extra_groups)

    for group_name, paths in groups.items():
        for path in paths:
            resolved = Path(path).expanduser().resolve()
            if resolved in seen:
                raise AssertionError(f"Leakage: {resolved} appears in {seen[resolved]} and {group_name}")
            seen[resolved] = group_name


def within_class_pairs(paths: list[Path]) -> list[tuple[Path, Path]]:
    """Return all unique within-class pairs."""
    sorted_paths = sorted(paths)
    return [(a, b) for idx, a in enumerate(sorted_paths) for b in sorted_paths[idx + 1 :]]


def _stringify_path(path: Path, relative_to: Path | None = None) -> str:
    if relative_to is not None:
        try:
            return Path(path).relative_to(relative_to).as_posix()
        except ValueError:
            pass
    return Path(path).as_posix()


def split_to_jsonable(
    split: dict[str, dict[str, list[Path]]],
    relative_to: Path | None = None,
) -> dict[str, dict[str, list[str]]]:
    """Convert a split containing Paths into JSON-safe relative path strings."""
    return {
        split_name: {
            class_name: [_stringify_path(path, relative_to) for path in paths]
            for class_name, paths in by_class.items()
        }
        for split_name, by_class in split.items()
    }


def split_from_jsonable(
    split: dict[str, dict[str, list[str]]],
    relative_to: Path | None = None,
) -> dict[str, dict[str, list[Path]]]:
    """Convert a JSON-safe split back to Paths."""
    base = Path(relative_to) if relative_to is not None else None
    return {
        split_name: {
            class_name: [base / path if base is not None else Path(path) for path in paths]
            for class_name, paths in by_class.items()
        }
        for split_name, by_class in split.items()
    }


def save_split_json(
    path: Path,
    split: dict[str, dict[str, list[Path]]],
    *,
    seed: int,
    k: int,
    val_per_class: int,
    category_root: Path,
    counts: dict[str, int],
) -> Path:
    """Write a split file with metadata and relative paths."""
    payload = {
        "seed": seed,
        "k": k,
        "val_per_class": val_per_class,
        "category_root": Path(category_root).as_posix(),
        "paths_relative_to": Path(category_root).as_posix(),
        "counts": counts,
        "split": split_to_jsonable(split, Path(category_root)),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    return path


def load_split_json(path: Path) -> dict[str, dict[str, list[Path]]]:
    """Load a split JSON produced by ``save_split_json``."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    return split_from_jsonable(payload["split"], Path(payload["paths_relative_to"]))
