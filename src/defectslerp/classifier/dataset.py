"""Image datasets for bottle classification."""

from __future__ import annotations

from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset

from defectslerp.data.mvtec import CLASS_NAMES
from defectslerp.data.transforms import preprocess_for_classifier


class BottleImageDataset(Dataset):
    """Paths with integer labels aligned to ``CLASS_NAMES`` order."""

    def __init__(self, items: list[tuple[Path, int]], resolution: int = 224) -> None:
        if not items:
            raise ValueError("Dataset cannot be empty.")
        self.items = items
        self.resolution = resolution

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        path, label = self.items[idx]
        with Image.open(path) as raw:
            image = raw.convert("RGB")
            tensor = preprocess_for_classifier(image, self.resolution)
        return tensor, label


def labeled_items_from_split_branch(split_branch: dict[str, list[Path]]) -> list[tuple[Path, int]]:
    """Merge one split dict (train/val/test) into ``(path, label_index)`` rows."""
    rows: list[tuple[Path, int]] = []
    for name in CLASS_NAMES:
        label = CLASS_NAMES.index(name)
        for path in split_branch.get(name, []):
            rows.append((path, label))
    return sorted(rows, key=lambda row: (row[1], row[0].as_posix()))
