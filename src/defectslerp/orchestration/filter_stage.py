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
    build_patchcore_bank,
    choose_filter,
    filter_by_classifier_confidence,
    filter_by_clip_score,
    filter_by_patchcore_bank,
    train_per_seed_kshot_filter,
)
from defectslerp.augmentation.metadata import SyntheticRecord, append_jsonl
from defectslerp.data.fewshot import load_split_json
from defectslerp.data.mvtec import BOTTLE_DEFECT_CLASSES, discover_mvtec_root, load_category
from defectslerp.orchestration.lora_stage import select_device, split_path_for_seed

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


def infer_defect_class_from_pair_folder(name: str) -> str | None:
    """Infer defect class from generated within-class pair folder names."""
    parsed = parse_pair_folder(name)
    if parsed is None:
        return None
    _idx, stem_a, _stem_b = parsed
    for class_name in sorted(BOTTLE_DEFECT_CLASSES, key=len, reverse=True):
        if stem_a == class_name or stem_a.startswith(f"{class_name}_"):
            return class_name
    return None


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


def _train_good_paths(cfg: dict[str, Any]) -> list[Path]:
    data_root = Path(cfg.get("paths", {}).get("data_root", "data"))
    category = cfg.get("data", {}).get("category", "bottle")
    mvtec_root = discover_mvtec_root(data_root, category)
    return load_category(mvtec_root, category).get("train_good", [])


def _kshot_defect_paths(cfg: dict[str, Any], seed: int) -> dict[str, list[Path]]:
    split_path = split_path_for_seed(cfg, seed)
    if not split_path.exists():
        raise FileNotFoundError(f"Split file missing: {split_path}. Run `make data` first.")
    split = load_split_json(split_path)
    train = split["train"]
    return {class_name: list(train.get(class_name, [])) for class_name in BOTTLE_DEFECT_CLASSES}


def _binary_filter_config(cfg: dict[str, Any], filtering_cfg: dict[str, Any]) -> dict[str, Any]:
    data_cfg = cfg.get("data", {})
    return {
        "device": filtering_cfg.get("device", "auto"),
        "resolution": int(
            filtering_cfg.get("binary_resolution", data_cfg.get("resolution_classifier", 224))
        ),
        "batch_size": int(filtering_cfg.get("binary_batch_size", 8)),
        "epochs": int(filtering_cfg.get("binary_epochs", filtering_cfg.get("epochs", 5))),
        "lr": float(filtering_cfg.get("binary_lr", 1e-4)),
        "num_workers": int(filtering_cfg.get("binary_num_workers", 0)),
        "pretrained": bool(filtering_cfg.get("binary_pretrained", True)),
        "weight_decay": float(filtering_cfg.get("binary_weight_decay", 1e-4)),
    }


def _apply_configured_filter(
    cfg: dict[str, Any],
    images: list[Path],
    clip_passes: list[bool],
    seed: int,
    out_base: Path,
) -> tuple[list[bool], str, dict[str, Any], str | None]:
    """Apply the leakage-safe non-CLIP filter route and return final pass flags."""
    filtering_cfg = cfg.get("filtering", {})
    primary = str(filtering_cfg.get("primary", "per_seed_kshot")).strip() or "per_seed_kshot"
    fallback = str(filtering_cfg.get("fallback", "patchcore_bank")).strip() or "patchcore_bank"
    min_pass_rate = float(filtering_cfg.get("min_pass_rate", 0.30))
    threshold = float(filtering_cfg.get("defect_prob_threshold", 0.5))
    route_meta: dict[str, Any] = {
        "clip_pass_count": sum(1 for passed in clip_passes if passed),
        "primary_configured": primary,
        "fallback_configured": fallback,
    }
    fallback_note: str | None = None

    train_good = _train_good_paths(cfg)
    filter_dir = out_base / "filters"
    filter_dir.mkdir(parents=True, exist_ok=True)

    if primary == "clip_score":
        route_meta["primary_pass_count"] = route_meta["clip_pass_count"]
        return clip_passes, "clip_score", route_meta, None

    if primary == "patchcore_bank":
        bank_path = build_patchcore_bank(
            train_good,
            filter_dir / f"patchcore_seed_{seed}.npz",
            {
                "resolution": int(filtering_cfg.get("patchcore_resolution", 128)),
            },
        )
        patch_passes = filter_by_patchcore_bank(
            images,
            bank_path,
            lower_percentile=float(filtering_cfg.get("patchcore_lower_percentile", 95.0)),
            upper_percentile=filtering_cfg.get("patchcore_upper_percentile"),
        )
        final = [bool(a and b) for a, b in zip(clip_passes, patch_passes, strict=True)]
        route_meta.update(
            {
                "patchcore_bank": bank_path.as_posix(),
                "patchcore_pass_count": sum(1 for passed in patch_passes if passed),
            }
        )
        return final, "clip_plus_patchcore_bank", route_meta, None

    if primary != "per_seed_kshot":
        raise ValueError("filtering.primary must be one of: per_seed_kshot, patchcore_bank, clip_score")

    classifier_path = filter_dir / f"per_seed_kshot_seed_{seed}.pt"
    train_per_seed_kshot_filter(
        train_good,
        _kshot_defect_paths(cfg, seed),
        classifier_path,
        seed,
        _binary_filter_config(cfg, filtering_cfg),
    )
    classifier_passes = filter_by_classifier_confidence(
        images,
        classifier_path,
        threshold=threshold,
        target_class_index=1,
    )
    final = [bool(a and b) for a, b in zip(clip_passes, classifier_passes, strict=True)]
    primary_pass_rate = sum(1 for passed in final if passed) / len(final) if final else 0.0
    route_meta.update(
        {
            "per_seed_kshot_checkpoint": classifier_path.as_posix(),
            "per_seed_kshot_pass_count": sum(1 for passed in classifier_passes if passed),
            "primary_combined_pass_rate": primary_pass_rate,
        }
    )
    route = "clip_plus_per_seed_kshot"

    if primary_pass_rate >= min_pass_rate or fallback != "patchcore_bank":
        if primary_pass_rate < min_pass_rate:
            fallback_note = (
                "Primary per-seed K-shot filter pass rate fell below min_pass_rate, "
                "but filtering.fallback is not patchcore_bank."
            )
        return final, route, route_meta, fallback_note

    bank_path = build_patchcore_bank(
        train_good,
        filter_dir / f"patchcore_seed_{seed}.npz",
        {
            "resolution": int(filtering_cfg.get("patchcore_resolution", 128)),
        },
    )
    patch_passes = filter_by_patchcore_bank(
        images,
        bank_path,
        lower_percentile=float(filtering_cfg.get("patchcore_lower_percentile", 95.0)),
        upper_percentile=filtering_cfg.get("patchcore_upper_percentile"),
    )
    final = [bool(a and b) for a, b in zip(clip_passes, patch_passes, strict=True)]
    route_meta.update(
        {
            "fallback_triggered": True,
            "patchcore_bank": bank_path.as_posix(),
            "patchcore_pass_count": sum(1 for passed in patch_passes if passed),
        }
    )
    fallback_note = "Primary per-seed K-shot filter pass rate fell below min_pass_rate; used PatchCore-bank fallback."
    return final, "clip_plus_patchcore_bank", route_meta, fallback_note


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

    clip_passes, cos_sims = filter_by_clip_score(
        images,
        prompt_pos=prompt_pos,
        prompt_neg=prompt_neg,
        threshold_pos=float(filtering_cfg.get("clip_threshold", 0.22)),
        margin=float(filtering_cfg.get("clip_margin", 0.02)),
        clip_model=clip_model,
        device=device,
        batch_size=batch_size,
    )

    passes, filter_name, route_meta, fallback_note = _apply_configured_filter(
        cfg,
        images,
        clip_passes,
        seed,
        out_base,
    )
    pass_rate = sum(1 for p in passes if p) / len(passes) if passes else 0.0
    recommended = choose_filter(pass_rate, float(filtering_cfg.get("min_pass_rate", 0.30)))

    accepted_dir = out_base / "accepted"
    rejected_dir = out_base / "rejected"
    if accepted_dir.exists():
        shutil.rmtree(accepted_dir)
    if rejected_dir.exists():
        shutil.rmtree(rejected_dir)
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
        defect_class = infer_defect_class_from_pair_folder(path.parent.name) or "synthetic"
        alpha = parse_alpha_png(path)

        dest_root = accepted_dir if passes[idx] else rejected_dir
        dest = dest_root / rel_suffix
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, dest)

        records.append(
            SyntheticRecord(
                id=f"{path.parent.name}_{path.stem}",
                defect_class=defect_class,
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
                filter_name=filter_name,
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
        "clip_pass_count": route_meta.get("clip_pass_count"),
        "filter_name": filter_name,
        "filter_route": filter_name,
        "filter_route_meta": route_meta,
        "recommended_route": recommended,
        "primary_configured": str(filtering_cfg.get("primary", "per_seed_kshot")),
        "fallback_configured": str(filtering_cfg.get("fallback", "patchcore_bank")),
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
