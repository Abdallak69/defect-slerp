"""Generation-quality stage for RQ3 (FID/KID/CLIP)."""

from __future__ import annotations

import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch

from defectslerp.data.fewshot import load_split_json
from defectslerp.data.mvtec import BOTTLE_DEFECT_CLASSES
from defectslerp.eval.quality import compute_clip_similarity, compute_fid, compute_kid
from defectslerp.orchestration.filter_stage import collect_generated_pngs
from defectslerp.orchestration.lora_stage import split_path_for_seed


def resolve_quality_seed(cfg: dict[str, Any]) -> int:
    """Return the seed whose generation/filter outputs should be scored."""
    qcfg = cfg.get("quality", {})
    if qcfg.get("seed") is not None:
        return int(qcfg["seed"])
    return int(cfg.get("diffusion", {}).get("seed", cfg.get("seed", 42)))


def resolve_quality_mode(cfg: dict[str, Any]) -> str:
    """Return the interpolation mode whose synthetic images should be scored."""
    qcfg = cfg.get("quality", {})
    if qcfg.get("mode"):
        return str(qcfg["mode"]).lower().strip()
    return str(cfg.get("interpolation", {}).get("mode", "diffusion")).lower().strip()


def resolve_quality_output_dir(cfg: dict[str, Any]) -> Path:
    """Return the output directory for the active quality run."""
    output_root = Path(cfg.get("paths", {}).get("output_root", "outputs"))
    seed = resolve_quality_seed(cfg)
    mode = resolve_quality_mode(cfg)
    return output_root / "quality" / f"seed_{seed}" / mode


def _select_quality_device(requested: str | None) -> str:
    if requested and requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def _real_defect_images(cfg: dict[str, Any], seed: int, split_name: str) -> list[Path]:
    split_path = split_path_for_seed(cfg, seed)
    if not split_path.exists():
        raise FileNotFoundError(f"Split file missing: {split_path}. Run `make data` first.")
    split = load_split_json(split_path)
    split_group = split.get(split_name)
    if split_group is None:
        raise ValueError(f"Split {split_name!r} not found in {split_path}.")

    images: list[Path] = []
    for class_name in BOTTLE_DEFECT_CLASSES:
        images.extend(split_group.get(class_name, []))
    return sorted(images)


def _synthetic_images(cfg: dict[str, Any], seed: int, mode: str) -> tuple[list[Path], str]:
    output_root = Path(cfg.get("paths", {}).get("output_root", "outputs"))
    qcfg = cfg.get("quality", {})
    source = str(qcfg.get("synthetic_source", "filtered_accepted")).strip().lower()

    filtered_dir = output_root / "filter" / f"seed_{seed}" / mode / "accepted"
    generated_dir = output_root / "generate" / f"seed_{seed}" / mode

    if source == "filtered_accepted":
        return sorted(filtered_dir.rglob("*.png")) if filtered_dir.is_dir() else [], source
    if source == "generated":
        return collect_generated_pngs(generated_dir), source
    if source == "auto":
        filtered = sorted(filtered_dir.rglob("*.png")) if filtered_dir.is_dir() else []
        if filtered:
            return filtered, "filtered_accepted"
        return collect_generated_pngs(generated_dir), "generated"
    raise ValueError("quality.synthetic_source must be one of: filtered_accepted, generated, auto")


def _copy_metric_inputs(paths: list[Path], dest: Path, prefix: str) -> Path:
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True, exist_ok=True)
    for idx, path in enumerate(paths):
        suffix = path.suffix.lower() or ".png"
        safe_stem = path.stem.replace("/", "_")
        shutil.copy2(path, dest / f"{prefix}_{idx:04d}_{safe_stem}{suffix}")
    return dest


def _summary(values: np.ndarray) -> dict[str, float]:
    return {
        "mean": float(values.mean()),
        "std": float(values.std(ddof=1)) if values.size > 1 else 0.0,
        "min": float(values.min()),
        "max": float(values.max()),
    }


def run_quality_stage(cfg: dict[str, Any]) -> dict[str, Any]:
    """Compute RQ3 quality metrics for one seed/mode and write a manifest."""
    qcfg = cfg.get("quality", {})
    seed = resolve_quality_seed(cfg)
    mode = resolve_quality_mode(cfg)
    output_root = Path(cfg.get("paths", {}).get("output_root", "outputs"))
    out_dir = resolve_quality_output_dir(cfg)
    metrics_path = out_dir / "quality_metrics.json"
    summary_path = output_root / "quality" / "summary.json"
    split_name = str(qcfg.get("real_split", "train")).strip() or "train"

    real_images = _real_defect_images(cfg, seed, split_name)
    synthetic_images, synthetic_source = _synthetic_images(cfg, seed, mode)

    if qcfg.get("dry_run", False):
        return {
            "dry_run": True,
            "seed": seed,
            "mode": mode,
            "real_images_found": len(real_images),
            "synthetic_images_found": len(synthetic_images),
            "synthetic_source": synthetic_source,
            "metrics_path": metrics_path.as_posix(),
        }

    if not real_images:
        raise FileNotFoundError(f"No real defect images found in split {split_name!r} for seed {seed}.")
    if not synthetic_images:
        raise FileNotFoundError(
            "No synthetic PNGs found for quality scoring. Run `make generate` and `make filter`, "
            "or set `quality.synthetic_source: generated` / `auto`."
        )

    inputs_dir = out_dir / "metric_inputs"
    real_dir = _copy_metric_inputs(real_images, inputs_dir / "real_defects", "real")
    synth_dir = _copy_metric_inputs(synthetic_images, inputs_dir / "synthetic_defects", "synth")

    device = _select_quality_device(qcfg.get("device", "auto"))
    fid_mode = str(qcfg.get("fid_mode", "clean"))
    fid_num_workers = int(qcfg.get("fid_num_workers", 0))
    min_floor = int(qcfg.get("min_real_floor_images", 4))

    fid_payload: dict[str, Any] = {"enabled": bool(qcfg.get("compute_fid", True))}
    kid_payload: dict[str, Any] = {"enabled": bool(qcfg.get("compute_kid", True))}

    floor_pair: tuple[Path, Path] | None = None
    if len(real_images) >= min_floor:
        floor_a = _copy_metric_inputs(real_images[0::2], inputs_dir / "real_floor_a", "real_a")
        floor_b = _copy_metric_inputs(real_images[1::2], inputs_dir / "real_floor_b", "real_b")
        floor_pair = (floor_a, floor_b)

    if fid_payload["enabled"]:
        fid_payload["real_synthetic"] = compute_fid(
            real_dir,
            synth_dir,
            mode=fid_mode,
            device=device,
            num_workers=fid_num_workers,
        )
        if floor_pair is not None:
            fid_payload["real_real_floor"] = compute_fid(
                floor_pair[0],
                floor_pair[1],
                mode=fid_mode,
                device=device,
                num_workers=fid_num_workers,
            )
        else:
            fid_payload["real_real_floor"] = None
            fid_payload["floor_note"] = f"Need at least {min_floor} real images for a real-real floor."

    if kid_payload["enabled"]:
        kid_payload["real_synthetic"] = compute_kid(
            real_dir,
            synth_dir,
            device=device,
            mode=fid_mode,
            num_workers=fid_num_workers,
        )
        if floor_pair is not None:
            kid_payload["real_real_floor"] = compute_kid(
                floor_pair[0],
                floor_pair[1],
                device=device,
                mode=fid_mode,
                num_workers=fid_num_workers,
            )
        else:
            kid_payload["real_real_floor"] = None
            kid_payload["floor_note"] = f"Need at least {min_floor} real images for a real-real floor."

    clip_payload: dict[str, Any] = {"enabled": bool(qcfg.get("compute_clip", True))}
    if clip_payload["enabled"]:
        prompt = str(qcfg.get("clip_prompt", "a defective bottle"))
        sims = compute_clip_similarity(
            synthetic_images,
            [prompt],
            model_name=str(qcfg.get("clip_model", "openai/clip-vit-base-patch32")),
            device=device,
            batch_size=int(qcfg.get("clip_batch_size", 8)),
        )[:, 0]
        clip_payload.update({"prompt": prompt, **_summary(sims)})

    fid_multiplier = float(qcfg.get("fid_floor_multiplier", 1.5))
    clip_threshold = float(qcfg.get("clip_threshold", 0.25))
    fid_supported: bool | None = None
    if fid_payload.get("real_synthetic") is not None and fid_payload.get("real_real_floor") is not None:
        fid_supported = bool(fid_payload["real_synthetic"] <= fid_multiplier * fid_payload["real_real_floor"])
    clip_supported: bool | None = None
    if clip_payload.get("mean") is not None:
        clip_supported = bool(clip_payload["mean"] >= clip_threshold)

    support_terms = [term for term in (fid_supported, clip_supported) if term is not None]
    rq3_supported = bool(all(support_terms)) if support_terms else None

    payload: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "seed": seed,
        "mode": mode,
        "real_split": split_name,
        "synthetic_source": synthetic_source,
        "n_real": len(real_images),
        "n_synthetic": len(synthetic_images),
        "real_dir": real_dir.as_posix(),
        "synthetic_dir": synth_dir.as_posix(),
        "fid": {**fid_payload, "floor_multiplier": fid_multiplier, "supported": fid_supported},
        "kid": kid_payload,
        "clip": {**clip_payload, "threshold": clip_threshold, "supported": clip_supported},
        "rq3": {
            "supported": rq3_supported,
            "fid_requirement": "FID(real,synth) <= fid_floor_multiplier * FID(real_a,real_b)",
            "clip_requirement": "mean CLIP(image,prompt) >= clip_threshold",
        },
        "artifacts": [metrics_path.as_posix()],
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(
        json.dumps(
            {
                "generated_at_utc": payload["generated_at_utc"],
                "latest_metrics_path": metrics_path.as_posix(),
                "latest": payload,
            },
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )

    return {
        "dry_run": False,
        "seed": seed,
        "mode": mode,
        "metrics_path": metrics_path.as_posix(),
        "summary_path": summary_path.as_posix(),
        "n_real": len(real_images),
        "n_synthetic": len(synthetic_images),
        "rq3_supported": rq3_supported,
    }
