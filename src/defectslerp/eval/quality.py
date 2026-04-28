"""Synthetic image quality metrics."""

from __future__ import annotations

from pathlib import Path

import numpy as np


def compute_fid(real_dir: Path, synth_dir: Path, mode: str = "clean", device: str = "cuda") -> float:
    """Compute FID via clean-fid."""
    raise NotImplementedError("Implement with clean_fid.fid.compute_fid.")


def compute_kid(real_dir: Path, synth_dir: Path, device: str = "cuda") -> float:
    """Compute KID for small-sample reporting."""
    raise NotImplementedError("Implement with a small-sample-safe KID routine.")


def compute_clip_similarity(
    images: list[Path],
    prompts: list[str],
    model_name: str = "openai/clip-vit-base-patch32",
) -> np.ndarray:
    """Compute image-text CLIP cosine similarities."""
    raise NotImplementedError("Implement with transformers CLIPModel.")
