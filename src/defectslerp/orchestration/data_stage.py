"""Data-stage orchestration."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from defectslerp.data.download import DEFAULT_MVTEC_URL, download_mvtec, extract_mvtec_archive
from defectslerp.data.fewshot import build_few_shot_split, save_split_json, verify_no_leakage
from defectslerp.data.mvtec import (
    BOTTLE_DEFECT_CLASSES,
    assert_bottle_counts,
    discover_mvtec_root,
    load_category,
)


def category_counts(files: dict[str, list[Path]]) -> dict[str, int]:
    """Summarize parsed MVTec file counts."""
    counts = {
        "train_good": len(files.get("train_good", [])),
        "test_good": len(files.get("test_good", [])),
    }
    for defect in BOTTLE_DEFECT_CLASSES:
        counts[f"test_{defect}"] = len(files.get(f"test_{defect}", []))
        counts[f"gt_{defect}"] = len(files.get(f"gt_{defect}", []))
    counts["test_defective_total"] = sum(counts[f"test_{defect}"] for defect in BOTTLE_DEFECT_CLASSES)
    return counts


def ensure_mvtec_available(cfg: dict[str, Any]) -> Path:
    """Return the MVTec root, downloading/extracting if configured and needed."""
    data_cfg = cfg.get("data", {})
    paths_cfg = cfg.get("paths", {})
    data_root = Path(paths_cfg.get("data_root", "data"))
    category = data_cfg.get("category", "bottle")

    try:
        return discover_mvtec_root(data_root, category)
    except FileNotFoundError:
        if not data_cfg.get("auto_download", True):
            raise

    archive = download_mvtec(
        data_root,
        url=data_cfg.get("download_url") or DEFAULT_MVTEC_URL,
        sha256=data_cfg.get("archive_sha256"),
        overwrite=bool(data_cfg.get("overwrite_download", False)),
    )
    extract_mvtec_archive(archive, data_root, overwrite=bool(data_cfg.get("overwrite_extract", False)))
    return discover_mvtec_root(data_root, category)


def run_data_stage(cfg: dict[str, Any]) -> list[Path]:
    """Parse MVTec bottle and write per-seed split JSON files."""
    data_cfg = cfg.get("data", {})
    mvtec_root = ensure_mvtec_available(cfg)
    category = data_cfg.get("category", "bottle")
    category_root = mvtec_root / category

    files = load_category(mvtec_root, category)
    if category == "bottle":
        assert_bottle_counts(files)
    counts = category_counts(files)

    # The official archive extracts category directories as read-only on some
    # systems, so keep generated metadata outside the raw dataset tree.
    split_dir = Path(cfg.get("paths", {}).get("data_root", "data")) / "splits" / category
    seeds = data_cfg.get("seeds", [42, 123, 2024])
    k = int(data_cfg.get("k_shot", 5))
    val_per_class = int(data_cfg.get("val_per_class", 3))

    written: list[Path] = []
    for seed in seeds:
        split = build_few_shot_split(files, k=k, seed=int(seed), val_per_class=val_per_class)
        verify_no_leakage(split)
        written.append(
            save_split_json(
                split_dir / f"seed_{seed}.json",
                split,
                seed=int(seed),
                k=k,
                val_per_class=val_per_class,
                category_root=category_root,
                counts=counts,
            )
        )

    return written
