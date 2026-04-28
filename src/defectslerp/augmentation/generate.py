"""Synthetic augmentation set generation skeleton."""

from __future__ import annotations

from pathlib import Path
from typing import Any


def generate_augmented_set(
    pairs: dict[str, list[tuple[Path, Path]]],
    alphas: list[float],
    pipeline_name: str,
    pipeline: Any | None,
    vae: Any,
    out_dir: Path,
    config: dict,
) -> Path:
    """Generate synthetic samples and write images plus provenance metadata."""
    raise NotImplementedError("Implement with interpolation pipelines and image saving.")


def save_with_metadata(
    images: list[Any],
    meta_records: list[dict],
    out_dir: Path,
    starting_id: int = 0,
) -> int:
    """Save tensors/images and append metadata records."""
    raise NotImplementedError("Implement after choosing tensor-to-PNG conversion.")
