"""VAE-only and diffusion-conditioned latent SLERP interpolation."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import torch
from PIL import Image

from defectslerp.data.transforms import preprocess_for_sd
from defectslerp.interpolation.slerp import slerp


def vae_encode(vae: Any, images: torch.Tensor, sample: bool = True) -> torch.Tensor:
    """Encode images to scaled SD latents (``* vae.config.scaling_factor``)."""
    dist = vae.encode(images).latent_dist
    latents = dist.sample() if sample else dist.mode()
    return latents * vae.config.scaling_factor


def vae_decode(vae: Any, latents: torch.Tensor) -> torch.Tensor:
    """Decode scaled SD latents to image tensors in ``[0, 1]``."""
    latents = latents / vae.config.scaling_factor
    decoded = vae.decode(latents, return_dict=False)[0]
    return (decoded / 2 + 0.5).clamp(0, 1)


def noise_latent(
    z: torch.Tensor,
    timestep: int,
    noise_scheduler: Any,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Add scheduler noise to a latent."""
    noise = torch.randn(z.shape, generator=generator, device=z.device, dtype=z.dtype)
    timesteps = torch.tensor([timestep], device=z.device, dtype=torch.long).expand(z.shape[0])
    return noise_scheduler.add_noise(z, noise, timesteps), noise


def _retrieve_timesteps():
    from diffusers.pipelines.stable_diffusion.pipeline_stable_diffusion import retrieve_timesteps

    return retrieve_timesteps


def denoise_partial(
    z_t: torch.Tensor,
    t_start: int,
    pipeline: Any,
    prompt: str,
    num_inference_steps: int = 50,
    guidance_scale: float = 7.5,
    generator: torch.Generator | None = None,
    negative_prompt: str | None = None,
) -> torch.Tensor:
    """Run scheduler denoising from a noisy latent ``z_t`` down to a clean latent.

    ``t_start`` is matched to the nearest timestep in the inference schedule (same
    convention as ``interpolation.t_strength``).
    """
    retrieve_timesteps = _retrieve_timesteps()
    scheduler = pipeline.scheduler
    device = pipeline.device if hasattr(pipeline, "device") else pipeline._execution_device
    timesteps, _ = retrieve_timesteps(scheduler, num_inference_steps, device, timesteps=None, sigmas=None)
    timesteps = timesteps.to(device=device)
    if timesteps.numel() == 0:
        raise ValueError("Scheduler returned no inference timesteps.")

    distances = (timesteps.float() - float(t_start)).abs()
    start_idx = int(distances.argmin())
    slice_ts = timesteps[start_idx:]

    # ``z_t`` must already match the noise level at ``timesteps[start_idx]``.
    latents = z_t

    do_cfg = guidance_scale is not None and float(guidance_scale) > 1.0
    prompt_embeds, negative_prompt_embeds = pipeline.encode_prompt(
        prompt,
        device,
        num_images_per_prompt=1,
        do_classifier_free_guidance=do_cfg,
        negative_prompt="" if negative_prompt is None else negative_prompt,
    )
    embeds = torch.cat([negative_prompt_embeds, prompt_embeds]) if do_cfg else prompt_embeds

    extra_step_kwargs = pipeline.prepare_extra_step_kwargs(generator, 0.0)
    gs = float(guidance_scale) if guidance_scale is not None else 1.0

    pipeline.unet.eval()
    with torch.no_grad():
        for t in slice_ts:
            latent_in = torch.cat([latents] * 2) if do_cfg else latents
            if hasattr(scheduler, "scale_model_input"):
                latent_in = scheduler.scale_model_input(latent_in, t)
            noise_pred = pipeline.unet(latent_in, t, encoder_hidden_states=embeds, return_dict=False)[0]
            if do_cfg:
                uncond, cond = noise_pred.chunk(2)
                noise_pred = uncond + gs * (cond - uncond)
            latents = scheduler.step(noise_pred, t, latents, **extra_step_kwargs, return_dict=False)[0]

    return latents


def diffusion_mix_then_denoise(
    z_clean: torch.Tensor,
    pipeline: Any,
    prompt: str,
    t_strength: int,
    num_inference_steps: int = 50,
    guidance_scale: float = 7.5,
    generator: torch.Generator | None = None,
    negative_prompt: str | None = None,
) -> torch.Tensor:
    """Noise a clean scaled latent toward ``t_strength``, then denoise back to ``t=0``."""
    retrieve_timesteps = _retrieve_timesteps()
    scheduler = pipeline.scheduler
    device = pipeline.device if hasattr(pipeline, "device") else pipeline._execution_device

    timesteps, _ = retrieve_timesteps(scheduler, num_inference_steps, device, timesteps=None, sigmas=None)
    timesteps = timesteps.to(device=device)
    distances = (timesteps.float() - float(t_strength)).abs()
    start_idx = int(distances.argmin())
    t0 = timesteps[start_idx]

    dtype = z_clean.dtype
    noise = torch.randn(
        z_clean.shape,
        generator=generator,
        device=z_clean.device,
        dtype=dtype,
    )
    t0_batch = t0.expand(z_clean.shape[0]).to(device=z_clean.device, dtype=torch.long)
    z_t = scheduler.add_noise(z_clean, noise, t0_batch)

    do_cfg = guidance_scale is not None and float(guidance_scale) > 1.0
    prompt_embeds, negative_prompt_embeds = pipeline.encode_prompt(
        prompt,
        device,
        num_images_per_prompt=1,
        do_classifier_free_guidance=do_cfg,
        negative_prompt="" if negative_prompt is None else negative_prompt,
    )
    embeds = torch.cat([negative_prompt_embeds, prompt_embeds]) if do_cfg else prompt_embeds

    extra_step_kwargs = pipeline.prepare_extra_step_kwargs(generator, 0.0)
    gs = float(guidance_scale) if guidance_scale is not None else 1.0
    latents = z_t

    pipeline.unet.eval()
    with torch.no_grad():
        for t in timesteps[start_idx:]:
            latent_in = torch.cat([latents] * 2) if do_cfg else latents
            if hasattr(scheduler, "scale_model_input"):
                latent_in = scheduler.scale_model_input(latent_in, t)
            noise_pred = pipeline.unet(latent_in, t, encoder_hidden_states=embeds, return_dict=False)[0]
            if do_cfg:
                uncond, cond = noise_pred.chunk(2)
                noise_pred = uncond + gs * (cond - uncond)
            latents = scheduler.step(noise_pred, t, latents, **extra_step_kwargs, return_dict=False)[0]

    return latents


def interpolate_pair_vae_only(
    img_a: torch.Tensor,
    img_b: torch.Tensor,
    alphas: list[float],
    vae: Any,
) -> list[torch.Tensor]:
    """Encode two images, SLERP between them in latent space, and VAE-decode each blend."""
    z_a = vae_encode(vae, img_a)
    z_b = vae_encode(vae, img_b)
    return [
        vae_decode(vae, slerp(z_a.flatten(), z_b.flatten(), alpha).reshape_as(z_a)) for alpha in alphas
    ]


def interpolate_pair_diffusion(
    img_a: torch.Tensor,
    img_b: torch.Tensor,
    alphas: list[float],
    t_strength: int,
    pipeline: Any,
    prompt: str,
    num_inference_steps: int = 50,
    guidance_scale: float = 7.5,
    generator: torch.Generator | None = None,
    negative_prompt: str | None = None,
) -> list[torch.Tensor]:
    """Encode, SLERP, noise/diffusion-refine, and decode each blend (E3-style)."""
    vae = pipeline.vae
    z_a = vae_encode(vae, img_a)
    z_b = vae_encode(vae, img_b)
    out: list[torch.Tensor] = []
    for alpha in alphas:
        z_mix = slerp(z_a.flatten(), z_b.flatten(), float(alpha)).reshape_as(z_a)
        latents = diffusion_mix_then_denoise(
            z_mix,
            pipeline,
            prompt,
            t_strength=t_strength,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            generator=generator,
            negative_prompt=negative_prompt,
        )
        out.append(vae_decode(vae, latents))
    return out


def _sanitize_pair_dirname(path_a: Path, path_b: Path) -> str:
    safe_a = re.sub(r"[^a-zA-Z0-9_.-]+", "_", path_a.stem)[:40]
    safe_b = re.sub(r"[^a-zA-Z0-9_.-]+", "_", path_b.stem)[:40]
    class_prefix = ""
    if path_a.parent.name == path_b.parent.name:
        safe_class = re.sub(r"[^a-zA-Z0-9_.-]+", "_", path_a.parent.name)[:40]
        class_prefix = f"{safe_class}_"
    return f"{class_prefix}{safe_a}__{safe_b}"


def tensor_chw_to_pil(image_01: torch.Tensor) -> Image.Image:
    """Convert a single ``1x3xHxW`` float image tensor to RGB PIL."""
    tensor = image_01.squeeze(0).detach().cpu().clamp(0, 1)
    arr = (tensor.permute(1, 2, 0).numpy() * 255.0).round().astype("uint8")
    return Image.fromarray(arr)


def generate_interpolation_grid(
    pairs: list[tuple[Path, Path]],
    alphas: list[float],
    pipeline_name: str,
    out_dir: Path,
    **pipeline_kwargs: Any,
) -> Path:
    """Generate PNGs for each pair and alpha; return the output directory.

    ``pipeline_kwargs`` must include ``vae`` for ``vae_only``, or ``pipeline`` (and
    diffusion hyperparameters) for ``diffusion`` mode.
    """
    mode = pipeline_name.lower().strip()
    out_dir.mkdir(parents=True, exist_ok=True)

    if mode == "vae_only":
        vae = pipeline_kwargs["vae"]
        resolution = int(pipeline_kwargs.get("resolution", 512))
        device = pipeline_kwargs.get("device", "cpu")
        dtype = pipeline_kwargs.get("dtype", torch.float32)
        for idx, (path_a, path_b) in enumerate(pairs):
            sub = out_dir / f"pair_{idx:03d}_{_sanitize_pair_dirname(path_a, path_b)}"
            sub.mkdir(parents=True, exist_ok=True)
            img_a = _load_sd_tensor(path_a, resolution, device, dtype)
            img_b = _load_sd_tensor(path_b, resolution, device, dtype)
            vae.to(device)
            vae.eval()
            with torch.no_grad():
                stacks = interpolate_pair_vae_only(img_a, img_b, alphas, vae)
            for alpha, stack in zip(alphas, stacks, strict=True):
                label = f"{alpha:.2f}".replace(".", "p")
                tensor_chw_to_pil(stack).save(sub / f"alpha_{label}.png")
        return out_dir

    if mode == "diffusion":
        pipeline = pipeline_kwargs["pipeline"]
        resolution = int(pipeline_kwargs.get("resolution", 512))
        device = pipeline_kwargs.get("device", str(pipeline.device))
        dtype = pipeline_kwargs.get("dtype", torch.float32)
        t_strength = int(pipeline_kwargs["t_strength"])
        num_inference_steps = int(pipeline_kwargs.get("num_inference_steps", 50))
        guidance_scale = float(pipeline_kwargs.get("guidance_scale", 7.5))
        negative_prompt = pipeline_kwargs.get("negative_prompt")
        prompts: list[str] = pipeline_kwargs["prompts"]
        seed = int(pipeline_kwargs.get("seed", 0))

        if len(prompts) != len(pairs):
            raise ValueError("prompts list must align with pairs")

        for idx, ((path_a, path_b), prompt) in enumerate(zip(pairs, prompts, strict=True)):
            sub = out_dir / f"pair_{idx:03d}_{_sanitize_pair_dirname(path_a, path_b)}"
            sub.mkdir(parents=True, exist_ok=True)
            img_a = _load_sd_tensor(path_a, resolution, device, dtype)
            img_b = _load_sd_tensor(path_b, resolution, device, dtype)
            gen = torch.Generator(device=device).manual_seed(seed + idx)
            stacks = interpolate_pair_diffusion(
                img_a,
                img_b,
                alphas,
                t_strength=t_strength,
                pipeline=pipeline,
                prompt=prompt,
                num_inference_steps=num_inference_steps,
                guidance_scale=guidance_scale,
                generator=gen,
                negative_prompt=negative_prompt,
            )
            for alpha, stack in zip(alphas, stacks, strict=True):
                label = f"{alpha:.2f}".replace(".", "p")
                tensor_chw_to_pil(stack).save(sub / f"alpha_{label}.png")
        return out_dir

    raise ValueError(f"Unknown pipeline_name {pipeline_name!r}; expected 'vae_only' or 'diffusion'.")


def _load_sd_tensor(path: Path, resolution: int, device: str | torch.device, dtype: torch.dtype) -> torch.Tensor:
    with Image.open(path) as raw:
        image = raw.convert("RGB")
        tensor = preprocess_for_sd(image, resolution).unsqueeze(0).to(device=device, dtype=dtype)
    return tensor
