"""CLIP gate + routing metadata for synthetic images produced by ``generate``."""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path
from typing import Any

import torch

from defectslerp.augmentation.filters import (
    MissingFilterDependencyError,
    choose_filter,
    filter_by_clip_score,
)
from defectslerp.augmentation.metadata import SyntheticRecord, append_jsonl
from defectslerp.orchestration.lora_stage import select_device

PAIR_DIR_RE = re.compile(r"^pair_(\d+)_(.+)__(.+)$")

DEFAULT_CLIP_POS = (
    "a photorealistic industrial inspection photograph of a glass bottle surface with a visible defect"
)
DEFAULT_CLIP_NEG = "a blurry cartoon or low quality computer graphics rendering"

_ALPHA_RE = re.compile(r"^alpha_(.+)\.png$", re.IGNORECASE)


def resolve_generate_output_dir(cfg: dict[str, Any]) -> Path:
    """Directory written by ``run_generate_stage`` for the active seed and interpolation mode."""
    output_root = Path(cfg.get("paths", {}).get("output_root", "outputs"))
    seed = int(cfg.get("diffusion", {}).get("seed", cfg.get("seed", 42)))
    mode = str(cfg.get("interpolation", {}).get("mode", "diffusion")).lower().strip()
    return output_root / "generate" / f"seed_{seed}" / mode


def parse_pair_folder(name: str) -> tuple[int, str, str] | None:
    """Parse ``pair_<idx>_<stem_a>__<stem_b>`` folder names from ``generate``."""
    match = PAIR_DIR_RE.match(name)
    if not match:
        return None
    return int(match.group(1)), match.group(2), match.group(3)


def parse_alpha_png(path: Path) -> float | None:
    """Invert ``alpha_<x>p<y>.png`` naming from interpolation export."""
    m = _ALPHA_RE.match(path.name)
    if not m:
        return None
    body = m.group(1)
    if "p" not in body:
        try:
            return float(body)
        except ValueError:
            return None
    whole, frac = body.split("p", 1)
    try:
        return float(f"{whole or '0'}.{frac}")
    except ValueError:
        return None


def collect_generated_pngs(generate_dir: Path) -> list[Path]:
    """All ``alpha_*.png`` leaves under a generate tree, sorted for reproducibility."""
    if not generate_dir.is_dir():
        return []
    paths = sorted(generate_dir.rglob("alpha_*.png"))
    return [p for p in paths if p.is_file()]


def run_filter_stage(cfg: dict[str, Any]) -> dict[str, Any]:
    """CLIP-filter synthetic PNGs and write accepted/rejected copies plus JSONL manifest."""
    filtering_cfg = cfg.get("filtering", {})
    interp_cfg = cfg.get("interpolation", {})
    seed = int(cfg.get("diffusion", {}).get("seed", cfg.get("seed", 42)))
    mode = str(interp_cfg.get("mode", "diffusion")).lower().strip()
    output_root = Path(cfg.get("paths", {}).get("output_root", "outputs"))
    out_base = output_root / "filter" / f"seed_{seed}" / mode

    generate_dir = resolve_generate_output_dir(cfg)
    images = collect_generated_pngs(generate_dir)

    if filtering_cfg.get("dry_run", False):
        return {
            "seed": seed,
            "mode": mode,
            "generate_dir": generate_dir.as_posix(),
            "images_found": len(images),
            "out_dir": out_base.as_posix(),
            "dry_run": True,
        }

    if not images:
        raise FileNotFoundError(
            f"No alpha_*.png files under {generate_dir}. Run `make generate` first "
            f"(or check interpolation.mode matches the generate output folder)."
        )

    prompt_pos = filtering_cfg.get("clip_prompt_pos") or DEFAULT_CLIP_POS
    prompt_neg = filtering_cfg.get("clip_prompt_neg") or DEFAULT_CLIP_NEG
    if filtering_cfg.get("clip_disable_negative", False):
        prompt_neg = None

    device = select_device(torch, filtering_cfg.get("device", "auto"))
    clip_model = str(filtering_cfg.get("clip_model", "openai/clip-vit-base-patch32"))
    batch_size = int(filtering_cfg.get("clip_batch_size", 8))

    passes, cos_sims = filter_by_clip_score(
        images,
        prompt_pos=prompt_pos,
        prompt_neg=prompt_neg,
        threshold_pos=float(filtering_cfg.get("clip_threshold", 0.22)),
        margin=float(filtering_cfg.get("clip_margin", 0.02)),
        clip_model=clip_model,
        device=device,
        batch_size=batch_size,
    )

    pass_rate = sum(1 for p in passes if p) / len(passes) if passes else 0.0
    recommended = choose_filter(pass_rate, float(filtering_cfg.get("min_pass_rate", 0.30)))
    fallback_note: str | None = None
    if recommended == "patchcore_bank":
        fallback_note = (
            "CLIP pass_rate fell below min_pass_rate; v1 filter stage still applies CLIP scores only. "
            "PatchCore fallback is not implemented yet."
        )

    accepted_dir = out_base / "accepted"
    rejected_dir = out_base / "rejected"
    accepted_dir.mkdir(parents=True, exist_ok=True)
    rejected_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = out_base / "filtered.jsonl"
    if manifest_path.exists():
        manifest_path.unlink()

    ts_raw = interp_cfg.get("t_strength")
    t_strength_val = int(ts_raw) if ts_raw is not None else None

    records: list[SyntheticRecord] = []
    for idx, path in enumerate(images):
        rel_suffix = path.relative_to(generate_dir)
        pair_info = parse_pair_folder(path.parent.name)
        _, stem_a, stem_b = pair_info if pair_info else (0, "", "")
        alpha = parse_alpha_png(path)

        dest_root = accepted_dir if passes[idx] else rejected_dir
        dest = dest_root / rel_suffix
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, dest)

        records.append(
            SyntheticRecord(
                id=f"{path.parent.name}_{path.stem}",
                defect_class="synthetic",
                pipeline=mode,
                alpha=float(alpha) if alpha is not None else -1.0,
                seed=seed,
                src_a=stem_a,
                src_b=stem_b,
                output_path=dest.as_posix(),
                t_strength=t_strength_val,
                lora_ckpt=None,
                prompt=prompt_pos,
                clip_sim=cos_sims[idx],
                defect_prob=None,
                filter_pass=passes[idx],
                filter_name="clip_score",
            )
        )

    append_jsonl(manifest_path, records)

    summary = {
        "seed": seed,
        "mode": mode,
        "generate_dir": generate_dir.as_posix(),
        "images": len(images),
        "pass_count": sum(1 for p in passes if p),
        "pass_rate": pass_rate,
        "recommended_route": recommended,
        "primary_configured": str(filtering_cfg.get("primary", "per_seed_kshot")),
        "fallback_note": fallback_note,
        "manifest": manifest_path.as_posix(),
        "out_dir": out_base.as_posix(),
        "dry_run": False,
    }
    (out_base / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")

    return summary


def dependency_error_message(exc: MissingFilterDependencyError) -> str:
    """CLI helper for missing CLIP/transformers."""
    return str(exc)
