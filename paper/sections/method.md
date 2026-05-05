# Method

**Data.** MVTec AD bottle category with few-shot splits per seed (`data/splits/bottle/`).
The MVTec AD dataset is distributed under CC BY-NC-SA 4.0; generated artifacts are for
non-commercial research use consistent with that license.

**Interpolation.** The submitted CPU pipeline uses VAE-only SLERP for ``E2``. GPU-based LoRA and diffusion-conditioned generation are optional future work and are not required for this result.

**Filtering.** CLIP cosine gate on synthetic PNGs (`filtering.*` thresholds).

**Classification.** ImageNet-pretrained ResNet-18 fine-tuned on train split; test metrics exported by the classify stage.

**Evaluation.** Per-seed metrics aggregated under ``outputs/eval/summary.json`` (Tier 0).

**Generation quality.** RQ3 metrics are written by ``make quality`` under
``outputs/quality/seed_<seed>/<mode>/quality_metrics.json``.
