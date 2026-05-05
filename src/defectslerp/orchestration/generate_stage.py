"""Interpolation / synthetic generation stage (E2 VAE SLERP vs E3 diffusion SLERP)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from defectslerp.data.fewshot import load_split_json
from defectslerp.data.mvtec import BOTTLE_DEFECT_CLASSES
from defectslerp.diffusion.lora import (
    MissingDiffusionDependencyError,
    load_lora_checkpoint,
    prompt_for_defect,
    require_diffusion_dependencies,
    require_vae_dependencies,
    torch_dtype_for_precision,
)
from defectslerp.interpolation.pipelines import generate_interpolation_grid
from defectslerp.orchestration.lora_stage import (
    ModelAccessError,
    select_device,
    split_path_for_seed,
)


def within_class_pairs(
    cfg: dict[str, Any],
    max_pairs: int | None = None,
    max_pairs_per_class: int | None = None,
) -> list[tuple[Path, Path, str]]:
    """Within-defect-class pairs from the train split; prompt class is that defect class.

    ``max_pairs`` is the legacy global cap. ``max_pairs_per_class`` is the CPU-submission path
    and keeps E2 synthetic samples balanced across bottle defect classes.
    """
    seed = int(cfg.get("diffusion", {}).get("seed", cfg.get("seed", 42)))
    split_path = split_path_for_seed(cfg, seed)
    if not split_path.exists():
        raise FileNotFoundError(f"Split file missing: {split_path}. Run `make data` first.")
    split = load_split_json(split_path)
    train = split["train"]
    pairs: list[tuple[Path, Path, str]] = []
    for defect_class in BOTTLE_DEFECT_CLASSES:
        paths = sorted(train.get(defect_class, []))
        class_count = 0
        for idx, path_a in enumerate(paths):
            for path_b in paths[idx + 1 :]:
                pairs.append((path_a, path_b, defect_class))
                class_count += 1
                if max_pairs is not None and len(pairs) >= max_pairs:
                    return pairs
                if max_pairs_per_class is not None and class_count >= max_pairs_per_class:
                    break
            if max_pairs_per_class is not None and class_count >= max_pairs_per_class:
                break
    return pairs


def resolve_lora_checkpoint(cfg: dict[str, Any]) -> Path:
    """Pick the newest ``step_*`` folder under ``outputs/lora/seed_<seed>/``."""
    explicit = cfg.get("generate", {}).get("lora_checkpoint")
    if explicit:
        path = Path(explicit).expanduser()
        return path if path.is_absolute() else Path.cwd() / path

    output_root = Path(cfg.get("paths", {}).get("output_root", "outputs"))
    seed = int(cfg.get("diffusion", {}).get("seed", cfg.get("seed", 42)))
    lora_dir = output_root / "lora" / f"seed_{seed}"
    if not lora_dir.is_dir():
        raise FileNotFoundError(
            f"LoRA output directory missing: {lora_dir}. Run `make lora` first or set generate.lora_checkpoint."
        )
    steps = sorted(
        (p for p in lora_dir.iterdir() if p.is_dir() and p.name.startswith("step_")),
        key=lambda p: int(p.name.split("_", 1)[1]),
    )
    if not steps:
        raise FileNotFoundError(f"No step_* checkpoints under {lora_dir}. Run `make lora` first.")
    return steps[-1]


def cross_class_pairs(cfg: dict[str, Any], max_pairs: int) -> list[tuple[Path, Path, str]]:
    """Backward-compatible alias; v1 uses within-class SLERP to preserve defect labels."""
    return within_class_pairs(cfg, max_pairs)


def run_generate_stage(cfg: dict[str, Any]) -> dict[str, Any]:
    """Load real defect pairs and write latent-interpolation PNGs under ``outputs/generate/``."""
    gen_cfg = cfg.get("generate", {})
    interp_cfg = cfg.get("interpolation", {})
    data_cfg = cfg.get("data", {})
    diffusion_cfg = cfg.get("diffusion", {})

    mode = str(interp_cfg.get("mode", "diffusion")).lower().strip()
    max_pairs_raw = gen_cfg.get("max_pairs")
    max_pairs_per_class_raw = gen_cfg.get("max_pairs_per_class")
    if max_pairs_raw is None and max_pairs_per_class_raw is None:
        max_pairs_raw = 6
    max_pairs = int(max_pairs_raw) if max_pairs_raw is not None else None
    max_pairs_per_class = (
        int(max_pairs_per_class_raw) if max_pairs_per_class_raw is not None else None
    )
    seed = int(diffusion_cfg.get("seed", cfg.get("seed", 42)))
    output_root = Path(cfg.get("paths", {}).get("output_root", "outputs"))
    out_dir = output_root / "generate" / f"seed_{seed}" / mode

    pairs_meta = within_class_pairs(
        cfg,
        max_pairs=max_pairs,
        max_pairs_per_class=max_pairs_per_class,
    )
    pair_paths = [(a, b) for a, b, _ in pairs_meta]
    prompts = [prompt_for_defect(prompt_class) for _, _, prompt_class in pairs_meta]
    pairs_by_class = {
        class_name: sum(1 for _a, _b, prompt_class in pairs_meta if prompt_class == class_name)
        for class_name in BOTTLE_DEFECT_CLASSES
    }

    if gen_cfg.get("dry_run", False):
        return {
            "seed": seed,
            "mode": mode,
            "pairs": len(pair_paths),
            "pairs_by_class": pairs_by_class,
            "out_dir": out_dir.as_posix(),
            "dry_run": True,
        }

    deps = require_vae_dependencies() if mode == "vae_only" else require_diffusion_dependencies()
    torch = deps["torch"]
    alphas = [float(x) for x in interp_cfg.get("alphas", [0.2, 0.4, 0.6, 0.8])]
    resolution = int(data_cfg.get("resolution_diffusion", 512))
    device = select_device(torch, diffusion_cfg.get("device", "auto"))
    dtype = torch_dtype_for_precision(torch, diffusion_cfg.get("precision", "fp16"), device)
    neg = gen_cfg.get("negative_prompt") or None

    try:
        if mode == "vae_only":
            base_model = diffusion_cfg.get("base_model", "Manojb/stable-diffusion-2-1-base")
            cache_dir = diffusion_cfg.get("cache_dir")
            cache_path = Path(cache_dir) if cache_dir else None
            vae = deps["AutoencoderKL"].from_pretrained(
                base_model,
                subfolder="vae",
                torch_dtype=dtype,
                cache_dir=str(cache_path) if cache_path else None,
                token=diffusion_cfg.get("hf_token"),
            )
            vae.to(device)
            vae.eval()
            generate_interpolation_grid(
                pair_paths,
                alphas,
                "vae_only",
                out_dir,
                vae=vae,
                resolution=resolution,
                device=device,
                dtype=dtype,
            )
        elif mode == "diffusion":
            checkpoint = resolve_lora_checkpoint(cfg)
            base_model = diffusion_cfg.get("base_model", "Manojb/stable-diffusion-2-1-base")
            cache_dir = diffusion_cfg.get("cache_dir")
            cache_path = Path(cache_dir) if cache_dir else None
            pipeline = load_lora_checkpoint(
                checkpoint,
                base_model,
                torch_dtype=dtype,
                token=diffusion_cfg.get("hf_token"),
                cache_dir=cache_path,
            )
            pipeline.to(device)
            pipeline.unet.eval()
            pipeline.vae.eval()
            generate_interpolation_grid(
                pair_paths,
                alphas,
                "diffusion",
                out_dir,
                pipeline=pipeline,
                prompts=prompts,
                t_strength=int(interp_cfg.get("t_strength", 350)),
                num_inference_steps=int(interp_cfg.get("num_inference_steps", 50)),
                guidance_scale=float(interp_cfg.get("guidance_scale", 7.5)),
                negative_prompt=neg,
                resolution=resolution,
                device=device,
                dtype=dtype,
                seed=seed,
            )
        else:
            raise ValueError(f"Unknown interpolation.mode {mode!r}; use 'vae_only' or 'diffusion'.")
    except FileNotFoundError:
        raise
    except OSError as exc:
        raise ModelAccessError(
            f"Could not access Hugging Face model '{diffusion_cfg.get('base_model', 'Manojb/stable-diffusion-2-1-base')}'. "
            "Accept the license if needed and run `huggingface-cli login`, or set `diffusion.hf_token`."
        ) from exc

    return {
        "seed": seed,
        "mode": mode,
        "pairs": len(pair_paths),
        "pairs_by_class": pairs_by_class,
        "out_dir": out_dir.as_posix(),
        "dry_run": False,
    }


def dependency_error_message(exc: MissingDiffusionDependencyError) -> str:
    """Return a concise CLI message for missing diffusion dependencies."""
    return str(exc)
