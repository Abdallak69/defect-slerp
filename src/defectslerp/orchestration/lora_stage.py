"""LoRA-stage orchestration."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from defectslerp.data.fewshot import load_split_json
from defectslerp.data.mvtec import BOTTLE_DEFECT_CLASSES
from defectslerp.diffusion.lora import (
    DEFAULT_TARGET_MODULES,
    MissingDiffusionDependencyError,
    build_train_dataloader,
    cycle_dataloader,
    prompt_for_defect,
    require_diffusion_dependencies,
    save_lora_checkpoint,
    setup_lora_unet,
    torch_dtype_for_precision,
    train_step,
    validation_generate,
)


class ModelAccessError(RuntimeError):
    """Raised when the configured Hugging Face model cannot be accessed."""


def lora_items_from_split(split_path: Path) -> list[tuple[Path, str]]:
    """Collect leakage-safe defect training items from one seed split."""
    split = load_split_json(split_path)
    items: list[tuple[Path, str]] = []
    for defect_class in BOTTLE_DEFECT_CLASSES:
        items.extend((path, defect_class) for path in split["train"].get(defect_class, []))
    if not items:
        raise ValueError(f"No defect train items found in split: {split_path}")
    return sorted(items, key=lambda item: (item[1], item[0].as_posix()))


def split_path_for_seed(cfg: dict[str, Any], seed: int) -> Path:
    """Return the generated split JSON path for a seed."""
    data_root = Path(cfg.get("paths", {}).get("data_root", "data"))
    category = cfg.get("data", {}).get("category", "bottle")
    return data_root / "splits" / category / f"seed_{seed}.json"


def select_device(torch: Any, requested: str | None = None) -> str:
    """Choose a runtime device for diffusion training."""
    if requested and requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _load_components(cfg: dict[str, Any], device: str, dtype: Any) -> dict[str, Any]:
    """Load SD components needed for a LoRA training dry-run."""
    deps = require_diffusion_dependencies()
    diffusion_cfg = cfg.get("diffusion", {})
    base_model = diffusion_cfg.get("base_model", "Manojb/stable-diffusion-2-1-base")
    cache_dir = diffusion_cfg.get("cache_dir")
    cache_path = Path(cache_dir) if cache_dir else None
    model_kwargs = {
        "cache_dir": cache_path,
        "token": diffusion_cfg.get("hf_token"),
    }

    try:
        tokenizer = deps["AutoTokenizer"].from_pretrained(
            base_model,
            subfolder="tokenizer",
            use_fast=False,
            **model_kwargs,
        )
        text_encoder = deps["CLIPTextModel"].from_pretrained(
            base_model,
            subfolder="text_encoder",
            torch_dtype=dtype,
            **model_kwargs,
        )
        vae = deps["AutoencoderKL"].from_pretrained(
            base_model,
            subfolder="vae",
            torch_dtype=dtype,
            **model_kwargs,
        )
        noise_scheduler = deps["DDPMScheduler"].from_pretrained(
            base_model,
            subfolder="scheduler",
            **model_kwargs,
        )
        unet, lora_config = setup_lora_unet(
            pretrained_model_name=base_model,
            rank=int(diffusion_cfg.get("rank", 8)),
            alpha=int(diffusion_cfg.get("alpha", 8)),
            target_modules=tuple(diffusion_cfg.get("target_modules", DEFAULT_TARGET_MODULES)),
            cache_dir=cache_path,
            torch_dtype=dtype,
            token=diffusion_cfg.get("hf_token"),
        )
    except OSError as exc:
        raise ModelAccessError(
            f"Could not access Hugging Face model '{base_model}'. For SD 2.1, accept the model "
            "license on Hugging Face and run `huggingface-cli login`, or set `diffusion.hf_token` "
            "in a local config that is not committed."
        ) from exc

    vae.requires_grad_(False)
    text_encoder.requires_grad_(False)
    vae.to(device)
    text_encoder.to(device)
    unet.to(device)

    return {
        "tokenizer": tokenizer,
        "text_encoder": text_encoder,
        "vae": vae,
        "noise_scheduler": noise_scheduler,
        "unet": unet,
        "lora_config": lora_config,
    }


def run_lora_stage(cfg: dict[str, Any]) -> dict[str, Any]:
    """Run a small LoRA dry-run on real K-shot defect images."""
    deps = require_diffusion_dependencies()
    torch = deps["torch"]
    diffusion_cfg = cfg.get("diffusion", {})
    data_cfg = cfg.get("data", {})
    seed = int(diffusion_cfg.get("seed", cfg.get("seed", 42)))
    split_path = split_path_for_seed(cfg, seed)
    if not split_path.exists():
        raise FileNotFoundError(f"Split file missing: {split_path}. Run `make data` first.")

    device = select_device(torch, diffusion_cfg.get("device", "auto"))
    dtype = torch_dtype_for_precision(torch, diffusion_cfg.get("precision", "fp16"), device)
    components = _load_components(cfg, device=device, dtype=dtype)

    items = lora_items_from_split(split_path)
    dataloader = build_train_dataloader(
        items,
        resolution=int(data_cfg.get("resolution_diffusion", 512)),
        batch_size=int(diffusion_cfg.get("batch_size", 1)),
        seed=seed,
        tokenizer=components["tokenizer"],
    )

    trainable_params = [param for param in components["unet"].parameters() if param.requires_grad]
    optimiser = torch.optim.AdamW(
        trainable_params,
        lr=float(diffusion_cfg.get("lr", 1e-4)),
        weight_decay=float(diffusion_cfg.get("weight_decay", 1e-2)),
    )

    dry_run = bool(diffusion_cfg.get("dry_run", True))
    steps = int(diffusion_cfg.get("dry_run_steps", 1) if dry_run else diffusion_cfg.get("steps", 3000))
    losses: list[float] = []
    iterator = cycle_dataloader(dataloader)
    for _ in range(steps):
        losses.append(
            train_step(
                next(iterator),
                components["vae"],
                components["text_encoder"],
                components["unet"],
                components["noise_scheduler"],
                optimiser,
                accelerator=None,
            )
        )

    output_root = Path(cfg.get("paths", {}).get("output_root", "outputs"))
    lora_output = output_root / "lora" / f"seed_{seed}"
    save_lora_checkpoint(components["unet"], lora_output, step=steps)

    validation_dir = lora_output / "validation"
    prompts = [prompt_for_defect(defect_class) for defect_class in BOTTLE_DEFECT_CLASSES]
    if bool(diffusion_cfg.get("run_validation_generation", False)):
        pipe = deps["StableDiffusionPipeline"].from_pretrained(
            diffusion_cfg.get("base_model", "Manojb/stable-diffusion-2-1-base"),
            unet=components["unet"],
            vae=components["vae"],
            text_encoder=components["text_encoder"],
            tokenizer=components["tokenizer"],
            torch_dtype=dtype,
            token=diffusion_cfg.get("hf_token"),
            safety_checker=None,
            requires_safety_checker=False,
        )
        pipe.to(device)
        validation_generate(pipe, prompts, validation_dir, step=steps, seed=seed)

    return {
        "seed": seed,
        "split_path": split_path.as_posix(),
        "num_items": len(items),
        "steps": steps,
        "losses": losses,
        "checkpoint_dir": (lora_output / f"step_{steps:06d}").as_posix(),
        "validation_dir": validation_dir.as_posix(),
    }


def dependency_error_message(exc: MissingDiffusionDependencyError) -> str:
    """Return a concise CLI message for missing diffusion dependencies."""
    return str(exc)
