"""Synthetic image quality metrics."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image


class MissingQualityDependencyError(RuntimeError):
    """Raised when optional quality-metric dependencies are missing."""


def compute_fid(
    real_dir: Path,
    synth_dir: Path,
    mode: str = "clean",
    device: str = "cuda",
    num_workers: int = 0,
) -> float:
    """Compute FID via clean-fid."""
    try:
        from cleanfid import fid
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise MissingQualityDependencyError(
            "FID requires `clean-fid`. Install eval extras: `pip install -e '.[eval]'`."
        ) from exc

    return float(
        fid.compute_fid(
            str(real_dir),
            str(synth_dir),
            mode=mode,
            device=device,
            num_workers=num_workers,
        )
    )


def compute_kid(
    real_dir: Path,
    synth_dir: Path,
    device: str = "cuda",
    mode: str = "clean",
    num_workers: int = 0,
) -> float:
    """Compute KID for small-sample reporting."""
    try:
        from cleanfid import fid
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise MissingQualityDependencyError(
            "KID requires `clean-fid`. Install eval extras: `pip install -e '.[eval]'`."
        ) from exc

    if not hasattr(fid, "compute_kid"):
        raise MissingQualityDependencyError("Installed `clean-fid` does not expose compute_kid.")

    return float(
        fid.compute_kid(
            str(real_dir),
            str(synth_dir),
            mode=mode,
            device=device,
            num_workers=num_workers,
        )
    )


def compute_clip_similarity(
    images: list[Path],
    prompts: list[str],
    model_name: str = "openai/clip-vit-base-patch32",
    device: str | None = None,
    batch_size: int = 8,
) -> np.ndarray:
    """Compute image-text CLIP cosine similarities."""
    if not images or not prompts:
        return np.zeros((len(images), len(prompts)), dtype=np.float32)

    try:
        from transformers import CLIPModel, CLIPProcessor
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise MissingQualityDependencyError(
            "CLIP quality scoring requires `transformers`. Install diffusion extras: "
            "`pip install -e '.[diffusion]'`."
        ) from exc

    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = CLIPModel.from_pretrained(model_name).to(dev)
    processor = CLIPProcessor.from_pretrained(model_name)
    model.eval()

    def _to_device(batch: dict[str, Any]) -> dict[str, Any]:
        return {k: v.to(dev) for k, v in batch.items()}

    with torch.no_grad():
        text_inputs = _to_device(
            processor(text=prompts, return_tensors="pt", padding=True, truncation=True)
        )
        text_emb = model.get_text_features(**text_inputs)
        text_emb = text_emb / text_emb.norm(dim=-1, keepdim=True)

    rows: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(images), batch_size):
            batch_paths = images[start : start + batch_size]
            pil_images: list[Image.Image] = []
            try:
                for path in batch_paths:
                    with Image.open(path) as raw:
                        pil_images.append(raw.convert("RGB"))
                image_inputs = _to_device(processor(images=pil_images, return_tensors="pt"))
                image_emb = model.get_image_features(**image_inputs)
                image_emb = image_emb / image_emb.norm(dim=-1, keepdim=True)
                sims = image_emb @ text_emb.T
                rows.append(sims.cpu().numpy().astype(np.float32))
            finally:
                for image in pil_images:
                    image.close()

    return np.concatenate(rows, axis=0) if rows else np.zeros((0, len(prompts)), dtype=np.float32)
