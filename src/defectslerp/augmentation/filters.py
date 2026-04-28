"""Leakage-safe synthetic-sample filters."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from PIL import Image


class MissingFilterDependencyError(RuntimeError):
    """Raised when optional filter dependencies (e.g. transformers CLIP) are missing."""


def filter_by_clip_score(
    images: list[Path],
    prompt_pos: str,
    prompt_neg: str | None = None,
    threshold_pos: float = 0.22,
    margin: float = 0.02,
    clip_model: str = "openai/clip-vit-base-patch32",
    device: str | None = None,
    batch_size: int = 8,
) -> tuple[list[bool], list[float]]:
    """Filter images by CLIP cosine similarity (L2-normalized ViT embeddings).

    Returns parallel lists of pass flags and positive-prompt cosine similarities.
    When ``prompt_neg`` is set, require ``cos_pos - cos_neg >= margin`` in addition
    to ``cos_pos >= threshold_pos``.
    """
    try:
        from transformers import CLIPModel, CLIPProcessor
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise MissingFilterDependencyError(
            "CLIP filtering requires `transformers`. Install diffusion extras: "
            "`pip install -r requirements.txt` or `pip install -e '.[diffusion]'`."
        ) from exc

    if not images:
        return [], []

    torch_mod = torch
    dev = device or ("cuda" if torch_mod.cuda.is_available() else "cpu")

    model = CLIPModel.from_pretrained(clip_model).to(dev)
    processor = CLIPProcessor.from_pretrained(clip_model)
    model.eval()

    texts_pos = [prompt_pos]
    texts_neg = [prompt_neg] if prompt_neg else None

    def _to_device(batch: dict[str, Any]) -> dict[str, Any]:
        return {k: v.to(dev) for k, v in batch.items()}

    with torch_mod.no_grad():
        t_pos = _to_device(processor(text=texts_pos, return_tensors="pt", padding=True))
        emb_pos = model.get_text_features(**t_pos)
        emb_pos = emb_pos / emb_pos.norm(dim=-1, keepdim=True)

        emb_neg = None
        if texts_neg:
            t_neg = _to_device(processor(text=texts_neg, return_tensors="pt", padding=True))
            emb_neg = model.get_text_features(**t_neg)
            emb_neg = emb_neg / emb_neg.norm(dim=-1, keepdim=True)

    passes: list[bool] = []
    cos_values: list[float] = []

    with torch_mod.no_grad():
        for start in range(0, len(images), batch_size):
            batch_paths = images[start : start + batch_size]
            pil_images = [Image.open(p).convert("RGB") for p in batch_paths]

            inputs = _to_device(processor(images=pil_images, return_tensors="pt", padding=True))
            img_emb = model.get_image_features(**inputs)
            img_emb = img_emb / img_emb.norm(dim=-1, keepdim=True)

            cos_p = (img_emb @ emb_pos.T).squeeze(-1)
            if emb_neg is not None:
                cos_n = (img_emb @ emb_neg.T).squeeze(-1)
                ok = (cos_p >= threshold_pos) & (cos_p - cos_n >= margin)
            else:
                ok = cos_p >= threshold_pos

            cos_values.extend([float(x) for x in cos_p.cpu().tolist()])
            passes.extend([bool(x) for x in ok.cpu().tolist()])

    return passes, cos_values


def train_per_seed_kshot_filter(
    train_good: list[Path],
    kshot_defects: dict[str, list[Path]],
    output_path: Path,
    seed: int,
    config: dict,
) -> Path:
    """Train the primary leakage-safe defect-vs-good filter for one seed."""
    raise NotImplementedError("Implement as a small binary ResNet-18.")


def filter_by_classifier_confidence(
    images: list[Path],
    classifier: Any,
    threshold: float = 0.5,
    target_class_index: int = 1,
) -> list[bool]:
    """Filter images by a leakage-safe binary classifier."""
    raise NotImplementedError("Implement with torch inference.")


def build_patchcore_bank(train_good: list[Path], output_path: Path, config: dict) -> Path:
    """Build the fallback train-good-only PatchCore memory bank."""
    raise NotImplementedError("Implement with frozen features from train/good only.")


def filter_by_patchcore_bank(
    images: list[Path],
    bank_path: Path,
    lower_percentile: float = 95.0,
    upper_percentile: float | None = None,
) -> list[bool]:
    """Filter by anomaly score from a train-good-only PatchCore bank."""
    raise NotImplementedError("Implement after PatchCore bank format is defined.")


def choose_filter(pass_rate: float, min_pass_rate: float = 0.30) -> str:
    """Return the active filter route from the v1.1 decision rule."""
    return "patchcore_bank" if pass_rate < min_pass_rate else "per_seed_kshot"
