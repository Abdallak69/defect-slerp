"""Synthetic augmentation set generation helpers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

from defectslerp.augmentation.metadata import SyntheticRecord, append_jsonl
from defectslerp.diffusion.lora import prompt_for_defect
from defectslerp.interpolation.pipelines import generate_interpolation_grid, tensor_chw_to_pil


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
    flat_pairs: list[tuple[Path, Path]] = []
    prompts: list[str] = []
    classes: list[str] = []
    for defect_class, class_pairs in sorted(pairs.items()):
        for pair in class_pairs:
            flat_pairs.append(pair)
            classes.append(defect_class)
            prompts.append(prompt_for_defect(defect_class))

    if not flat_pairs:
        raise ValueError("No source pairs supplied for synthetic generation.")

    pipeline_kwargs: dict[str, Any] = {
        "resolution": int(config.get("resolution", config.get("resolution_diffusion", 512))),
        "device": config.get("device", "cpu"),
        "dtype": config.get("dtype", torch.float32),
    }
    mode = pipeline_name.lower().strip()
    if mode == "vae_only":
        pipeline_kwargs["vae"] = vae
    elif mode == "diffusion":
        if pipeline is None:
            raise ValueError("Diffusion generation requires a pipeline instance.")
        pipeline_kwargs.update(
            {
                "pipeline": pipeline,
                "prompts": prompts,
                "t_strength": int(config.get("t_strength", 350)),
                "num_inference_steps": int(config.get("num_inference_steps", 50)),
                "guidance_scale": float(config.get("guidance_scale", 7.5)),
                "negative_prompt": config.get("negative_prompt"),
                "seed": int(config.get("seed", 0)),
            }
        )
    else:
        raise ValueError("pipeline_name must be 'vae_only' or 'diffusion'.")

    generate_interpolation_grid(flat_pairs, alphas, mode, out_dir, **pipeline_kwargs)

    records: list[SyntheticRecord] = []
    for pair_idx, ((src_a, src_b), defect_class) in enumerate(zip(flat_pairs, classes, strict=True)):
        pair_dir = next(out_dir.glob(f"pair_{pair_idx:03d}_*"), None)
        if pair_dir is None:
            continue
        for alpha, image_path in zip(alphas, sorted(pair_dir.glob("alpha_*.png")), strict=False):
            records.append(
                SyntheticRecord(
                    id=f"{pair_dir.name}_{image_path.stem}",
                    defect_class=defect_class,
                    pipeline=mode,
                    alpha=float(alpha),
                    seed=int(config.get("seed", 0)),
                    src_a=src_a.as_posix(),
                    src_b=src_b.as_posix(),
                    output_path=image_path.as_posix(),
                    t_strength=int(config["t_strength"]) if config.get("t_strength") is not None else None,
                    lora_ckpt=str(config.get("lora_ckpt")) if config.get("lora_ckpt") else None,
                    prompt=prompt_for_defect(defect_class) if mode == "diffusion" else None,
                )
            )

    append_jsonl(out_dir / "synthetic.jsonl", records)
    (out_dir / "manifest.json").write_text(
        json.dumps(
            {
                "pipeline": mode,
                "pairs": len(flat_pairs),
                "alphas": [float(a) for a in alphas],
                "records": len(records),
                "metadata": (out_dir / "synthetic.jsonl").as_posix(),
            },
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    return out_dir


def save_with_metadata(
    images: list[Any],
    meta_records: list[dict],
    out_dir: Path,
    starting_id: int = 0,
) -> int:
    """Save tensors/images and append metadata records."""
    out_dir.mkdir(parents=True, exist_ok=True)
    metadata_path = out_dir / "metadata.jsonl"
    count = 0
    with metadata_path.open("a", encoding="utf-8") as handle:
        for offset, (image, meta) in enumerate(zip(images, meta_records, strict=True)):
            image_id = starting_id + offset
            path = out_dir / f"synthetic_{image_id:06d}.png"
            _to_pil(image).save(path)
            payload = dict(meta)
            payload.setdefault("id", image_id)
            payload["output_path"] = path.as_posix()
            handle.write(json.dumps(payload, sort_keys=True) + "\n")
            count += 1
    return starting_id + count


def _to_pil(image: Any) -> Image.Image:
    if isinstance(image, Image.Image):
        return image.convert("RGB")
    if isinstance(image, torch.Tensor):
        tensor = image.detach().cpu()
        if tensor.ndim == 4:
            return tensor_chw_to_pil(tensor)
        if tensor.ndim == 3:
            return tensor_chw_to_pil(tensor.unsqueeze(0))
        raise ValueError(f"Unsupported tensor image shape: {tuple(tensor.shape)}")
    if isinstance(image, np.ndarray):
        arr = image
        if arr.dtype != np.uint8:
            arr = np.clip(arr, 0, 1) * 255.0 if arr.max(initial=0) <= 1.0 else np.clip(arr, 0, 255)
            arr = arr.round().astype("uint8")
        if arr.ndim == 3 and arr.shape[0] in {1, 3} and arr.shape[-1] not in {1, 3}:
            arr = np.moveaxis(arr, 0, -1)
        return Image.fromarray(arr).convert("RGB")
    raise TypeError(f"Unsupported image type: {type(image).__name__}")
