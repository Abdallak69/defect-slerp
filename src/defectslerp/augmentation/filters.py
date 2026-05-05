"""Leakage-safe synthetic-sample filters."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import models

from defectslerp.data.transforms import preprocess_for_classifier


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
            pil_images: list[Any] = []
            try:
                for path in batch_paths:
                    with Image.open(path) as raw:
                        pil_images.append(raw.convert("RGB"))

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
            finally:
                for image in pil_images:
                    image.close()

    return passes, cos_values


def train_per_seed_kshot_filter(
    train_good: list[Path],
    kshot_defects: dict[str, list[Path]],
    output_path: Path,
    seed: int,
    config: dict,
) -> Path:
    """Train the primary leakage-safe defect-vs-good filter for one seed."""
    items: list[tuple[Path, int]] = [(Path(path), 0) for path in train_good]
    for paths in kshot_defects.values():
        items.extend((Path(path), 1) for path in paths)
    if not train_good:
        raise ValueError("At least one train-good image is required for the binary filter.")
    if not any(label == 1 for _, label in items):
        raise ValueError("At least one K-shot defect image is required for the binary filter.")

    cfg = config or {}
    device = _select_device(cfg.get("device", "auto"))
    resolution = int(cfg.get("resolution", 224))
    batch_size = int(cfg.get("batch_size", 8))
    epochs = int(cfg.get("epochs", 5))
    lr = float(cfg.get("lr", 1e-4))

    rng = torch.Generator().manual_seed(seed)
    loader = DataLoader(
        _BinaryImageDataset(items, resolution),
        batch_size=batch_size,
        shuffle=True,
        generator=rng,
        num_workers=int(cfg.get("num_workers", 0)),
    )

    try:
        weights = models.ResNet18_Weights.DEFAULT if cfg.get("pretrained", True) else None
        model = models.resnet18(weights=weights)
    except TypeError:  # pragma: no cover - older torchvision fallback
        model = models.resnet18(pretrained=bool(cfg.get("pretrained", True)))
    model.fc = torch.nn.Linear(model.fc.in_features, 2)
    model.to(device)
    optimiser = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=float(cfg.get("weight_decay", 1e-4)))
    criterion = torch.nn.CrossEntropyLoss()

    model.train()
    losses: list[float] = []
    for _epoch in range(epochs):
        running = 0.0
        n_seen = 0
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)
            optimiser.zero_grad(set_to_none=True)
            loss = criterion(model(images), labels)
            loss.backward()
            optimiser.step()
            running += float(loss.detach().cpu()) * images.shape[0]
            n_seen += images.shape[0]
        losses.append(running / max(n_seen, 1))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "resolution": resolution,
            "seed": int(seed),
            "train_good_n": len(train_good),
            "defect_n": sum(len(v) for v in kshot_defects.values()),
            "losses": losses,
        },
        output_path,
    )
    return output_path


def filter_by_classifier_confidence(
    images: list[Path],
    classifier: Any,
    threshold: float = 0.5,
    target_class_index: int = 1,
) -> list[bool]:
    """Filter images by a leakage-safe binary classifier."""
    if not images:
        return []
    device = _select_device(getattr(classifier, "device", None))
    resolution = int(getattr(classifier, "resolution", 224))

    model: Any
    if isinstance(classifier, Path | str):
        payload = torch.load(classifier, map_location=device)
        resolution = int(payload.get("resolution", resolution))
        model = models.resnet18(weights=None)
        model.fc = torch.nn.Linear(model.fc.in_features, 2)
        model.load_state_dict(payload["model_state_dict"])
    else:
        model = classifier
    model.to(device)
    model.eval()

    passes: list[bool] = []
    with torch.no_grad():
        for path in images:
            with Image.open(path) as raw:
                image = raw.convert("RGB")
                tensor = preprocess_for_classifier(image, resolution).unsqueeze(0).to(device)
            logits = model(tensor)
            probs = torch.softmax(logits, dim=-1)
            passes.append(bool(float(probs[0, target_class_index].detach().cpu()) >= threshold))
    return passes


def build_patchcore_bank(train_good: list[Path], output_path: Path, config: dict) -> Path:
    """Build the fallback train-good-only PatchCore memory bank."""
    if not train_good:
        raise ValueError("At least one train-good image is required to build a PatchCore bank.")
    cfg = config or {}
    resolution = int(cfg.get("resolution", 128))
    features = np.asarray([_image_feature(Path(path), resolution) for path in train_good], dtype=np.float32)
    centroid = features.mean(axis=0, keepdims=True)
    train_scores = np.linalg.norm(features - centroid, axis=1)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_path,
        features=features,
        centroid=centroid.astype(np.float32),
        train_scores=train_scores.astype(np.float32),
        resolution=np.asarray([resolution], dtype=np.int32),
    )
    return output_path


def filter_by_patchcore_bank(
    images: list[Path],
    bank_path: Path,
    lower_percentile: float = 95.0,
    upper_percentile: float | None = None,
) -> list[bool]:
    """Filter by anomaly score from a train-good-only PatchCore bank."""
    if not images:
        return []
    bank = np.load(bank_path)
    centroid = bank["centroid"]
    train_scores = bank["train_scores"]
    resolution = int(bank["resolution"][0])
    lower = float(np.percentile(train_scores, lower_percentile))
    upper = float(np.percentile(train_scores, upper_percentile)) if upper_percentile is not None else None

    passes: list[bool] = []
    for image in images:
        feat = _image_feature(Path(image), resolution)[None, :]
        score = float(np.linalg.norm(feat - centroid, axis=1)[0])
        ok = score >= lower
        if upper is not None:
            ok = ok and score <= upper
        passes.append(bool(ok))
    return passes


def choose_filter(pass_rate: float, min_pass_rate: float = 0.30) -> str:
    """Return the active filter route from the v1.1 decision rule."""
    return "patchcore_bank" if pass_rate < min_pass_rate else "per_seed_kshot"


class _BinaryImageDataset(Dataset):
    def __init__(self, items: list[tuple[Path, int]], resolution: int) -> None:
        self.items = items
        self.resolution = resolution

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        path, label = self.items[idx]
        with Image.open(path) as raw:
            image = raw.convert("RGB")
            return preprocess_for_classifier(image, self.resolution), int(label)


def _select_device(requested: str | None) -> str:
    if requested and requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _image_feature(path: Path, resolution: int) -> np.ndarray:
    with Image.open(path) as raw:
        image = raw.convert("RGB").resize((resolution, resolution))
        arr = np.asarray(image, dtype=np.float32) / 255.0
        coarse = np.asarray(image.resize((4, 4)), dtype=np.float32).reshape(-1) / 255.0
    mean = arr.mean(axis=(0, 1))
    std = arr.std(axis=(0, 1))
    return np.concatenate([mean, std, coarse]).astype(np.float32)
