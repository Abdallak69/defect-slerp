"""Stable Diffusion LoRA dry-run utilities."""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from PIL import Image

from defectslerp.data.transforms import preprocess_for_sd

DEFAULT_TARGET_MODULES = ("to_k", "to_q", "to_v", "to_out.0")
DEFECT_PROMPT_TEMPLATE = (
    "a photo of a bottle with {defect_class} defect, industrial inspection, photo-realistic"
)


class MissingDiffusionDependencyError(RuntimeError):
    """Raised when the diffusion stack is not installed."""


@dataclass(frozen=True)
class LoRATrainItem:
    """One real defect image used for leakage-safe LoRA training."""

    path: Path
    defect_class: str
    prompt: str


class LoRATrainDataset:
    """Tiny dataset wrapper for SD-normalised real defect images."""

    def __init__(self, items: list[LoRATrainItem], resolution: int = 512) -> None:
        if not items:
            raise ValueError("LoRA training dataset cannot be empty.")
        self.items = items
        self.resolution = resolution

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        item = self.items[idx]
        with Image.open(item.path) as raw:
            image = raw.convert("RGB")
            pixel_values = preprocess_for_sd(image, self.resolution)
        return {
            "pixel_values": pixel_values,
            "prompt": item.prompt,
            "defect_class": item.defect_class,
            "path": str(item.path),
        }


def prompt_for_defect(defect_class: str) -> str:
    """Return the class-specific LoRA conditioning prompt."""
    return DEFECT_PROMPT_TEMPLATE.format(defect_class=defect_class)


def require_diffusion_dependencies() -> dict[str, Any]:
    """Import the heavy diffusion dependencies only when the LoRA stage runs."""
    try:
        import torch
        import torch.nn.functional as functional
        from diffusers import (
            AutoencoderKL,
            DDPMScheduler,
            StableDiffusionPipeline,
            UNet2DConditionModel,
        )
        from peft import LoraConfig
        from transformers import AutoTokenizer, CLIPTextModel
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise MissingDiffusionDependencyError(
            "The LoRA stage requires the diffusion extras. Install them with "
            "`pip install -r requirements.txt` or `pip install -e '.[diffusion]'`."
        ) from exc

    return {
        "torch": torch,
        "functional": functional,
        "AutoencoderKL": AutoencoderKL,
        "AutoTokenizer": AutoTokenizer,
        "CLIPTextModel": CLIPTextModel,
        "DDPMScheduler": DDPMScheduler,
        "LoraConfig": LoraConfig,
        "StableDiffusionPipeline": StableDiffusionPipeline,
        "UNet2DConditionModel": UNet2DConditionModel,
    }


def require_vae_dependencies() -> dict[str, Any]:
    """Import only the dependencies needed for CPU VAE-only SLERP generation."""
    try:
        import torch
        from diffusers import AutoencoderKL
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise MissingDiffusionDependencyError(
            "VAE-only generation requires the CPU extras. Install them with "
            "`pip install -r requirements.txt` or `pip install -e '.[cpu]'`."
        ) from exc

    return {
        "torch": torch,
        "AutoencoderKL": AutoencoderKL,
    }


def torch_dtype_for_precision(torch: Any, precision: str, device: str) -> Any:
    """Choose a safe dtype for the requested precision and device."""
    if precision == "fp16" and device == "cuda":
        return torch.float16
    return torch.float32


def setup_lora_unet(
    pretrained_model_name: str = "Manojb/stable-diffusion-2-1-base",
    rank: int = 8,
    alpha: int = 8,
    target_modules: tuple[str, ...] = DEFAULT_TARGET_MODULES,
    cache_dir: Path | None = None,
    torch_dtype: Any | None = None,
    token: str | None = None,
) -> tuple[Any, Any]:
    """Load a U-Net and attach LoRA adapters."""
    deps = require_diffusion_dependencies()
    lora_config = deps["LoraConfig"](
        r=rank,
        lora_alpha=alpha,
        init_lora_weights="gaussian",
        target_modules=list(target_modules),
    )
    unet = deps["UNet2DConditionModel"].from_pretrained(
        pretrained_model_name,
        subfolder="unet",
        cache_dir=cache_dir,
        torch_dtype=torch_dtype,
        token=token,
    )
    unet.requires_grad_(False)
    unet.add_adapter(lora_config)
    unet.train()
    return unet, lora_config


def build_train_dataloader(
    items: list[tuple[Path, str]],
    resolution: int = 512,
    batch_size: int = 1,
    seed: int = 42,
    tokenizer: Any | None = None,
    num_workers: int = 0,
) -> Any:
    """Build the LoRA training DataLoader."""
    dataset = LoRATrainDataset(
        [
            LoRATrainItem(path=Path(path), defect_class=defect_class, prompt=prompt_for_defect(defect_class))
            for path, defect_class in items
        ],
        resolution=resolution,
    )
    generator = torch.Generator()
    generator.manual_seed(seed)

    def collate(batch: list[dict[str, Any]]) -> dict[str, Any]:
        prompts = [sample["prompt"] for sample in batch]
        out = {
            "pixel_values": torch.stack([sample["pixel_values"] for sample in batch]),
            "prompts": prompts,
            "defect_classes": [sample["defect_class"] for sample in batch],
            "paths": [sample["path"] for sample in batch],
        }
        if tokenizer is not None:
            out["input_ids"] = tokenizer(
                prompts,
                padding="max_length",
                max_length=tokenizer.model_max_length,
                truncation=True,
                return_tensors="pt",
            ).input_ids
        return out

    return torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        generator=generator,
        collate_fn=collate,
    )


def train_step(
    batch: dict[str, Any],
    vae: Any,
    text_encoder: Any,
    unet: Any,
    noise_scheduler: Any,
    optimiser: Any,
    accelerator: Any,
) -> float:
    """Run one LoRA denoising objective step."""
    deps = require_diffusion_dependencies()
    torch = deps["torch"]
    functional = deps["functional"]
    if "input_ids" not in batch:
        raise ValueError("Batch must include tokenized `input_ids`; pass tokenizer to build_train_dataloader.")

    device = next(unet.parameters()).device
    dtype = next(unet.parameters()).dtype
    pixel_values = batch["pixel_values"].to(device=device, dtype=dtype)
    input_ids = batch["input_ids"].to(device=device)

    with torch.no_grad():
        latents = vae.encode(pixel_values).latent_dist.sample()
        latents = latents * vae.config.scaling_factor
        encoder_hidden_states = text_encoder(input_ids)[0]

    noise = torch.randn_like(latents)
    timesteps = torch.randint(
        0,
        noise_scheduler.config.num_train_timesteps,
        (latents.shape[0],),
        device=device,
    ).long()
    noisy_latents = noise_scheduler.add_noise(latents, noise, timesteps)
    model_pred = unet(noisy_latents, timesteps, encoder_hidden_states).sample

    prediction_type = getattr(noise_scheduler.config, "prediction_type", "epsilon")
    target = (
        noise_scheduler.get_velocity(latents, noise, timesteps)
        if prediction_type == "v_prediction"
        else noise
    )
    loss = functional.mse_loss(model_pred.float(), target.float(), reduction="mean")

    if accelerator is not None:
        accelerator.backward(loss)
    else:
        loss.backward()
    optimiser.step()
    optimiser.zero_grad(set_to_none=True)
    return float(loss.detach().cpu())


def validation_generate(
    pipeline: Any,
    prompts: list[str],
    output_dir: Path,
    step: int,
    seed: int = 0,
) -> None:
    """Generate validation grids during LoRA training."""
    deps = require_diffusion_dependencies()
    torch = deps["torch"]
    output_dir.mkdir(parents=True, exist_ok=True)
    generator = torch.Generator(device=pipeline.device).manual_seed(seed)
    images = pipeline(
        prompts,
        num_inference_steps=5,
        guidance_scale=7.5,
        generator=generator,
    ).images
    for idx, image in enumerate(images):
        image.save(output_dir / f"step_{step:06d}_{idx:02d}.png")


def save_lora_checkpoint(unet: Any, output_dir: Path, step: int) -> None:
    """Save LoRA adapter weights and training state."""
    checkpoint_dir = output_dir / f"step_{step:06d}"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    try:
        from diffusers import StableDiffusionPipeline
        from peft import get_peft_model_state_dict

        StableDiffusionPipeline.save_lora_weights(
            checkpoint_dir,
            unet_lora_layers=get_peft_model_state_dict(unet),
            safe_serialization=True,
        )
    except ImportError:  # pragma: no cover - dependency fallback
        unet.save_pretrained(checkpoint_dir)


def load_lora_checkpoint(
    path: Path,
    base_model: str = "Manojb/stable-diffusion-2-1-base",
    *,
    torch_dtype: Any | None = None,
    token: str | None = None,
    cache_dir: Path | None = None,
) -> Any:
    """Load a Stable Diffusion pipeline with LoRA weights attached."""
    deps = require_diffusion_dependencies()
    kwargs: dict[str, Any] = {
        "safety_checker": None,
        "requires_safety_checker": False,
    }
    if torch_dtype is not None:
        kwargs["torch_dtype"] = torch_dtype
    if cache_dir is not None:
        kwargs["cache_dir"] = str(cache_dir)
    if token is not None:
        kwargs["token"] = token
    pipeline = deps["StableDiffusionPipeline"].from_pretrained(base_model, **kwargs)
    try:
        pipeline.load_lora_weights(path, prefix=None)
    except TypeError:  # pragma: no cover - older diffusers without prefix kwarg
        pipeline.load_lora_weights(path)
    return pipeline


def cycle_dataloader(dataloader: Any) -> Any:
    """Cycle a tiny few-shot dataloader indefinitely."""
    return itertools.cycle(dataloader)
