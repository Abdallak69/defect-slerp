# Superseded planning document

This file is an archived planning/specification document for an earlier GPU-oriented project plan.
It is not the submitted artefact. The submitted coursework path is CPU-only and is documented in
`README.md` and `SUBMISSION.md`.

# Diffusion latent interpolation for defect augmentation: a 3-day project plan

**Course:** HKU DASE 3156 Computer Vision and Applications · **Format:** Solo research project, 3 days · **Compute:** Google Colab free tier (T4, 15 GB VRAM, 12 h session cap) · **Dataset:** MVTec AD, "bottle" category · **Deliverable:** Working code + ICCV/CVPR/WACV-style paper.

This document is the full planning and specification package. It corrects several technical claims in the original brief (notably the "1-hour SD 2.1 LoRA" estimate, which is unrealistic), grounds every quantitative target in cited 2023–2026 literature, and is written to be executed by a single student under tight Colab constraints.

---

## 1. Project overview

### 1.1 Problem statement and gap

Industrial visual inspection has converged toward near-saturated benchmarks for *unsupervised binary anomaly detection* on MVTec AD: PatchCore (Roth et al., CVPR 2022) reports 99.1 % image-level AUROC; SimpleNet (Liu et al., CVPR 2023) 99.6 %; RealNet (Zhang et al., CVPR 2024) 99.65 %; Dinomaly (CVPR 2025) ~99.6 %; the recently released MVTec AD 2 (Heckler-Kram et al., IJCV 2026) was created specifically because MVTec AD is "saturated near 100 % AUROC". **The remaining gap is not detection but *defect classification* under a few-shot regime** — the practical industrial task of telling `broken_large` from `broken_small` from `contamination` after seeing only a handful of labelled examples per defect type. Few-shot multi-class defect classification numbers are far below detection numbers and vary wildly across categories (DFMGAN ResNet-34 accuracy on bottle 56–63 %, AnomalyDiffusion 90–95 %, DefectFill 97–100 %; Song et al., CVPR 2025, Table 3).

The *generative augmentation* sub-field has emerged to close this gap. AnomalyDiffusion (Hu et al., AAAI 2024), DualAnoDiff (Jin et al., CVPR 2025), DefectFill (Song et al., CVPR 2025), and AnoGen (Gui et al., ECCV 2024) all fine-tune a diffusion model on a few real defects and synthesise additional training data. None of them, however, performs **geodesic interpolation between two real defect latents as the augmentation operator**. The closest precedent is Diff-II / Inversion Circle Interpolation (Wang et al., arXiv:2408.16266, 2024), which performs DDIM-inversion-space circular interpolation on natural fine-grained datasets but has not been evaluated on industrial defects, and GeNIe (Koohpayegani et al., ECCV 2024), which uses SDEdit noise level rather than a SLERP between two real samples.

The specific contribution of this project is therefore tightly framed: **does spherical linear interpolation (SLERP) between two real defect images, executed in a fine-tuned latent-diffusion VAE space and refined by partial denoising under a category-specific LoRA prior, produce synthetic defects that improve a 5-shot ResNet-18 classifier above (a) no augmentation, (b) classical augmentation, and crucially (c) the same SLERP operator without the diffusion prior?** Pipeline (c) vs. (d) is the project's load-bearing ablation: it isolates whether observed gains come from the geodesic itself or from the learned diffusion prior denoising the geodesic.

### 1.2 Goals, objectives, success criteria

**Primary research question (RQ1).** Does diffusion-conditioned latent SLERP improve macro-F1 of a 5-shot ResNet-18 defect classifier on MVTec AD/bottle relative to a no-augmentation baseline by ≥ 5 percentage points (mean over 3 seeds, paired Wilcoxon p < 0.05)?

**Secondary research question (RQ2).** Does the diffusion prior — i.e., partial denoising after SLERP — contribute a non-trivial fraction of any improvement, measured as ≥ 2 pp macro-F1 advantage of pipeline D over pipeline C, paired and seeded?

**Quality target (RQ3).** Synthetic defects from pipeline D should obtain FID ≤ 1.5 × FID of real intra-class defect pairs (clean-fid library, Parmar et al., CVPR 2022) and CLIP-cosine similarity ≥ 0.25 to the prompt `"a defective bottle"`.

**Numerical targets** (justified by AnomalyDiffusion Table 4, DualAnoDiff Table 3, DefectFill Table 3 — all reporting ResNet-18/34 classification on MVTec AD): baseline ResNet-18 5-shot macro-F1 ≈ 0.55–0.65 on bottle; reasonable target with diffusion-SLERP augmentation 0.75–0.85; aspirational 0.90+. The project is **graded as successful if RQ1 and RQ2 are answered with statistical clarity in either direction** — a clean negative result with rigorous ablation is acceptable for a top-tier-conference-quality submission.

### 1.3 Scope

**In scope.** One MVTec AD category (bottle); SD 2.1-base + LoRA fine-tune (NOT SDXL, NOT SD 2.1 768-v); 5-shot regime with K = 5 real defects per defect class; four augmentation conditions plus one combined; ResNet-18 ImageNet-pretrained as the only downstream classifier; FID and CLIP similarity for generation quality; macro-F1, per-class F1, AUROC (one-vs-rest), and confusion matrices for downstream evaluation; 3 random seeds {42, 123, 2024}.

**Out of scope.** Multi-category transfer; full MVTec AD evaluation; SDXL or v-prediction SD; ControlNet or inpainting variants; mask-conditioned generation (which would compete with AnomalyDiffusion's spatial encoder); pixel-level segmentation; deployment / latency optimisation; comparison against AnomalyDiffusion / DualAnoDiff via re-running their codebases (cited as published numbers only).

**Deferred (future work).** Generalisation across the 14 remaining MVTec AD categories; SLERP on DDIM-inverted noise (NoiseDiffusion, Zheng et al., ICML 2024) rather than VAE latents; combination with AnomalyDiffusion's spatial embedding; an MVTec-FS (Lyu et al., AAAI 2025) episodic protocol evaluation.

### 1.4 Risk register

| ID | Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|---|
| R1 | LoRA fails to converge / produces noise | Medium | High | Use HF-default config (rank 8, α=8, lr 1e-4, target `to_q,to_k,to_v,to_out.0`); validate every 250 steps; if loss > 0.25 after 1k steps, bump rank to 16 and/or train text encoder. |
| R2 | fp16 NaN / black-image bug on SD 2.1 (a known issue per Stability-AI README) | High if not pre-empted | Critical | Force SDPA attention (`pipe.unet.set_attn_processor(AttnProcessor2_0())`); set `ATTN_PRECISION=fp16` env var; sanity-check first validation generation is not all-black. |
| R3 | VAE reconstruction quality on bottle is poor (textured glass, specular highlights) | Medium | Medium | Pre-compute reconstruction PSNR/SSIM on 20 train images before continuing; if SSIM < 0.85, fall back to 256×256 to reduce VAE load and increase batch size. |
| R4 | SLERP between two defect latents drifts to non-defect (mode collapse to "good") | High | High | CLIP-filter generations against `"a defective bottle, broken glass"`; discard any with CLIP-sim < 0.22 or with `defect-vs-good` ResNet probability < 0.5. |
| R5 | Classifier overfits at K=5 | Very high | Inherent | Strong regularisation (weight decay 5e-4, dropout 0.5 on FC, label smoothing 0.1); early stopping on validation macro-F1; freeze all but the last residual block in run 1. |
| R6 | Colab T4 GPU not allocated on a given day | Medium | Critical | Pre-cache SD 2.1-base fp16 weights to Drive (`HF_HOME=/content/drive/MyDrive/hf_cache`); fall back to Kaggle (30 h/week, T4×2) or RunPod ($0.20/h) on day 2 if needed. |
| R7 | 12 h session timeout mid-LoRA-training | Medium | High | `--checkpointing_steps=500` to Drive; resumable training script; never schedule a single run > 4 h. |
| R8 | Idle disconnect (~90 min) loses runtime | Medium | Medium | Lightweight keep-alive cell (manually clicked ≤ 80 min) — do *not* automate aggressively; Google ToS discourages it. |
| R9 | Diffusers / peft API drift (peft ≥ 0.17 required by recent diffusers; old peft 0.7 breaks) | Medium | High | Pin versions in `requirements.txt` (see §2.g). |
| R10 | "1-hour LoRA fine-tune" assumption in original brief is wrong | Certain | Schedule | Budget **3–4 h per LoRA run**, not 1 h; this is hard-coded in the §3 schedule. HF's official SD 1.5 LoRA tutorial reports 5 h on a 2080 Ti, and a T4 is ~3× slower in fp16 tensor TFLOPS. |
| R11 | MVTec AD download server intermittently unreachable (reported since late 2025) | Low–Medium | High | Primary URL `mvtec.com/company/research/datasets/mvtec-ad`; fallback `Voxel51/mvtec-ad` on HuggingFace; second fallback IEEE DataPort DOI 10.21227/facx-1j76. |
| R12 | Statistical power at 3 seeds × 5-shot is weak | High | Medium | Pre-register comparisons; use paired Wilcoxon signed-rank not Welch t-test; report effect sizes (Cohen's d) alongside p-values; if budget permits, add seeds {7, 99}. |
| R13 | License compliance (MVTec AD is CC BY-NC-SA 4.0) | Low | Medium | The course project is academic non-commercial; flag the licence prominently in the paper, do not redistribute generated images publicly, attach `LICENSE.txt` in the repo. |

### 1.5 Alignment with DASE 3156 CLOs

CLO 2 ("apply CV algorithms to real-world problems") is satisfied by the end-to-end MVTec pipeline. CLO 3 ("design and evaluate experimental protocols rigorously") is satisfied by the 4-condition factorial × 3 seeds × paired-test design and the (c)-vs-(d) ablation. CLO 4 ("communicate findings to a technical audience") is satisfied by the conference-format paper write-up.

---

## 2. Detailed implementation plan, module by module

A monorepo layout is assumed:

```
defectslerp/
├── README.md
├── requirements.txt
├── configs/
│   ├── base.yaml
│   └── ablation_grid.yaml
├── data/                  # (gitignored; populated at runtime)
├── checkpoints/
├── outputs/
│   ├── lora/
│   ├── synthetic/         # generated images + metadata.jsonl
│   └── runs/              # classifier seed runs
├── src/
│   ├── data/
│   ├── diffusion/
│   ├── interpolation/
│   ├── augmentation/
│   ├── classifier/
│   ├── eval/
│   └── orchestration/
└── notebooks/
    ├── 00_setup_drive.ipynb
    ├── 01_inspect_data.ipynb
    ├── 02_lora_train.ipynb
    ├── 03_generate_synthetic.ipynb
    ├── 04_train_classifier.ipynb
    └── 05_results_and_figures.ipynb
```

### 2.a Data collection and preprocessing module

**Purpose.** Robustly download MVTec AD, parse the bottle category, and produce all DataLoaders needed for diffusion fine-tuning, generation, and few-shot classification.

**Inputs.** Download URL, target Drive path, category name, image resolution (256 or 512), few-shot K, random seed.

**Outputs.** Cleanly split tensors / file-lists in `data/bottle/{splits.json, train_good/, fewshot_K5/seed42/...}`.

**Dependencies (pinned).**

```
torch>=2.4,<2.7
torchvision>=0.19
pillow>=10.3
numpy>=1.26
pandas>=2.2
albumentations>=1.4
scikit-learn>=1.4
tqdm>=4.66
```

**File layout.**

```
src/data/
├── __init__.py
├── download.py
├── mvtec.py        # MVTecBottleDataset, splits
├── transforms.py   # SD-normalisation vs ImageNet-normalisation
└── fewshot.py      # K-shot index generation, per-seed
```

**Function signatures.**

```python
def download_mvtec(
    dest: pathlib.Path,
    url: str = "https://www.mydrive.ch/shares/38536/3830184030e49fe74747669442f0f283/download/420938113-1629952094/mvtec_anomaly_detection.tar.xz",
    sha256: Optional[str] = None,
    overwrite: bool = False,
) -> pathlib.Path:
    """Download and extract MVTec AD (~5 GB). Verifies SHA-256 if provided.
    Raises RuntimeError if the official URL is unreachable; in that case
    the caller should use the HuggingFace mirror (Voxel51/mvtec-ad) or
    IEEE DataPort DOI 10.21227/facx-1j76 (Bergmann 2025)."""

def load_category(
    root: pathlib.Path, category: str = "bottle"
) -> dict[str, list[pathlib.Path]]:
    """Return a dict keyed by split/defect: 
    {'train_good': [...], 'test_good': [...],
     'test_broken_large': [...], 'test_broken_small': [...],
     'test_contamination': [...], 'gt_broken_large': [...], ...}.
    Bottle: 209 train/good, 20 test/good, 63 test defective across three
    defect classes (Bergmann et al., IJCV 2021, Table 1)."""

def build_few_shot_split(
    files: dict[str, list[pathlib.Path]],
    K: int = 5,
    seed: int = 42,
    val_per_class: int = 3,
) -> dict[str, dict[str, list[pathlib.Path]]]:
    """Construct K-shot training set, validation set, and held-out test
    set per seed. Defect classes: broken_large, broken_small,
    contamination, good. Returns:
        {'train':  {cls: [K paths]},
         'val':    {cls: [val_per_class paths]},
         'test':   {cls: [remaining paths]}}.
    All splits are disjoint and reproducible from (K, seed)."""

class MVTecBottleDataset(torch.utils.data.Dataset):
    def __init__(
        self,
        items: list[tuple[pathlib.Path, int]],
        resolution: int = 256,
        normalise: Literal["sd", "imagenet"] = "imagenet",
        augment: Optional[albumentations.Compose] = None,
    ) -> None: ...
    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]: ...

def preprocess_for_sd(img: PIL.Image.Image, size: int = 512) -> torch.Tensor:
    """Resize (bicubic) → centre-crop → ToTensor → normalise to [-1, 1].
    Required SD VAE input convention (HuggingFace diffusers)."""

def preprocess_for_classifier(img: PIL.Image.Image, size: int = 224) -> torch.Tensor:
    """Resize-shorter-side → centre-crop → ToTensor → ImageNet
    mean/std normalisation. Note the 224 resolution differs from the
    LoRA training resolution (512) — the classifier uses standard
    ImageNet preprocessing regardless of generation resolution."""

def get_dataloader(
    dataset: torch.utils.data.Dataset,
    batch_size: int,
    shuffle: bool,
    num_workers: int = 2,
    pin_memory: bool = True,
) -> torch.utils.data.DataLoader: ...
```

**Key facts to encode in the dataset class.** Bottle images are 900 × 900 RGB PNG (Bergmann et al. 2021, IJCV Table 1). Per-defect-class counts of the 63 defective test images are *not* listed in the primary IJCV table; community sources cite broken_large = 20, broken_small = 22, contamination = 21 — **the loader must `assert` the parsed counts at runtime against a tolerance and log them rather than hard-coding**. Train split contains *only* "good" (no defects), so the K-shot defect samples must be drawn from `test/<defect>/`, with the remainder of test reserved as held-out. The module must also expose a `verify_no_leakage()` helper that checks set-disjointedness across train, val, test, *and* the indices used for diffusion fine-tuning.

### 2.b Diffusion fine-tuning module (LoRA)

**Purpose.** Fine-tune SD 2.1-base on the pooled defect images of bottle (`broken_large + broken_small + contamination`, total ~63 images) using LoRA, conditioned on per-class text prompts.

**Inputs.** SD 2.1-base, the K-shot training images per defect class, defect-class prompts, hyperparameter dict.

**Outputs.** LoRA adapter weights (~6–12 MB at rank 8), validation grids, training-loss CSV.

**Dependencies (pinned, current as of April 2026).**

```
diffusers==0.36.0
peft>=0.17.0,<0.20
transformers>=4.44,<4.50
accelerate>=0.34
bitsandbytes>=0.43
xformers==0.0.28.post3   # optional; SDPA suffices on T4
safetensors>=0.4
```

**Critical configuration choices.**

- **Base model**: `Manojb/stable-diffusion-2-1-base` (mirror of SD 2.1 base, 512×512, ε-prediction). NOT `stable-diffusion-2-1` which is 768×768 v-prediction and harder to fine-tune stably. The U-Net has ~865 M parameters; the VAE shares the SD 1.x AutoencoderKL (~83.7 M, downsampling factor 8); the text encoder is OpenCLIP ViT-H/14 (~354 M).
- **Resolution**: 512×512 if VRAM permits batch ≥ 1, otherwise 256×256. The proposal allows either; **the recommended default is 512** because (i) the VAE was trained at 512 and reconstructs glass textures more faithfully there, (ii) SD 2.1-base produces visibly worse outputs at 256 due to attention-receptive-field mismatch.
- **Precision**: fp16. T4 has compute capability 7.5 and *does not support bf16* (vLLM issue #1157 and confirmed by Stability AI). Mixed-precision via `accelerate` `--mixed_precision=fp16`.
- **Attention backend**: PyTorch SDPA (default in diffusers ≥ 0.27). xformers optional. **SDPA or xformers is essentially mandatory on SD 2.1** because Stability AI's README explicitly warns: *"Per default, the attention operation of the model is evaluated at full precision when xformers is not installed. To enable fp16 (which can cause numerical instabilities with the vanilla attention module on the v2.1 model), run your script with `ATTN_PRECISION=fp16`"*. Without this, training silently NaNs and validation produces all-black images.
- **LoRA rank**: 8 (start). HF default is 4; community for SD 1.x/2.x uses 4–16. Rank 8 fits comfortably in 15 GB and gives sufficient capacity for ~60 defect images.
- **LoRA α**: 8 (= rank). HF diffusers default. Equivalent scale factor 1.0.
- **Target modules**: `["to_k", "to_q", "to_v", "to_out.0"]` (HF default in `train_text_to_image_lora.py`). This targets *both self-attention and cross-attention* in every transformer block of the U-Net (32 attention blocks × 2 = 64 attention sub-layers). Cross-attention only is an alternative that halves the parameter count but typically underperforms for stylistic adaptation.
- **Optimiser**: AdamW (β₁=0.9, β₂=0.999, weight_decay=1e-2, ε=1e-8). HF default. Switch to 8-bit AdamW via bitsandbytes only if OOM.
- **Learning rate**: 1e-4 with constant schedule and 100-step linear warmup. HF default for LoRA. Full DreamBooth would be ~1e-6; LoRA tolerates 100× higher because only ~1 % of weights update.
- **Batch size**: 1, with `gradient_accumulation_steps=4` → effective 4. Confirmed feasible on T4 at 512 × fp16 + SDPA without gradient checkpointing.
- **Steps**: 1500 minimum, 3000 default, 5000 maximum. The "1 hour" claim in the original brief is unrealistic; 3000 steps takes ~2.5–3 h on T4 (~1.5–2 s/it observed in community Colab notebooks; HF reports 5 h on 2080 Ti at 15 000 steps).
- **Gradient checkpointing**: off by default; enable only if OOM at rank > 8.
- **Validation**: every 250 steps, generate four 512×512 images from prompts `"a photo of a bottle with broken_large defect, industrial inspection, photo-realistic"` and the analogous broken_small / contamination prompts. Save to Drive.
- **Checkpointing**: every 500 steps to Drive; full state (LoRA weights + optimiser + scheduler + RNG) so training can resume after Colab disconnect.

**Conditioning strategy and trade-off.** Two options exist. **Option A — class-token text prompts** (`"a photo of a bottle with broken_large defect"`, …): simplest, no extra optimisation, but relies on SD's text encoder mapping these multi-word phrases to coherent latent directions; with only ~20 images per defect class this is risky. **Option B — Textual Inversion tokens** (`<broken_large>`, `<broken_small>`, `<contamination>`): trains 768-D embedding tokens jointly with the LoRA, gives crisper class separation, but adds complexity and another failure mode. **Recommendation: Option A** for the 3-day timeline; the class names happen to be common-vocabulary words, so the text encoder already has reasonable priors. If validation generations are visibly mode-collapsed, switch to Option B on day 2.

**Function signatures.**

```python
def setup_lora_unet(
    pretrained_model_name: str = "Manojb/stable-diffusion-2-1-base",
    rank: int = 8,
    alpha: int = 8,
    target_modules: tuple[str, ...] = ("to_k", "to_q", "to_v", "to_out.0"),
    init_weights: Literal["gaussian"] = "gaussian",
    cache_dir: Optional[pathlib.Path] = None,
) -> tuple[UNet2DConditionModel, peft.LoraConfig]:
    """Load SD 2.1-base U-Net (fp16), freeze its weights, attach a
    PEFT LoRA adapter to the specified attention projection modules.
    Returns (unet_with_adapter, lora_config). Configures SDPA attention
    processor to avoid the SD 2.1 fp16 NaN bug."""

def build_train_dataloader(
    items: list[tuple[pathlib.Path, str]],   # (image_path, defect_class)
    resolution: int = 512,
    batch_size: int = 1,
    seed: int = 42,
) -> torch.utils.data.DataLoader: ...

def train_step(
    batch: dict[str, torch.Tensor],
    vae: AutoencoderKL,                       # frozen, fp16
    text_encoder: CLIPTextModel,              # frozen, fp16
    unet: UNet2DConditionModel,               # LoRA-trainable
    noise_scheduler: DDPMScheduler,
    optimiser: torch.optim.Optimizer,
    accelerator: accelerate.Accelerator,
) -> float:
    """Single LoRA training step. (1) Encode image to latent z0 via
    frozen VAE.  (2) Sample timestep t ~ U(0, T) and Gaussian noise eps.
    (3) z_t = scheduler.add_noise(z0, eps, t).  (4) Encode prompt text
    to context.  (5) Predict eps_hat = unet(z_t, t, context).
    (6) loss = MSE(eps_hat, eps).  Returns scalar loss."""

def validation_generate(
    pipeline: StableDiffusionPipeline,
    prompts: list[str],
    output_dir: pathlib.Path,
    step: int,
    seed: int = 0,
) -> None: ...

def save_lora_checkpoint(
    unet: UNet2DConditionModel,
    output_dir: pathlib.Path,
    step: int,
) -> None: ...

def load_lora_checkpoint(
    path: pathlib.Path,
    base_model: str = "Manojb/stable-diffusion-2-1-base",
) -> StableDiffusionPipeline: ...
```

**Skeleton of the training loop.**

```python
accelerator = Accelerator(mixed_precision="fp16",
                          gradient_accumulation_steps=4)
vae, text_encoder, tokenizer, unet, noise_scheduler = load_components(...)
unet = setup_lora_unet(unet, rank=8, alpha=8)
optimiser = torch.optim.AdamW(filter_lora_params(unet),
                              lr=1e-4, weight_decay=1e-2)
unet, optimiser, dl = accelerator.prepare(unet, optimiser, dl)
for step in range(args.max_steps):
    batch = next(dl_iter)
    with accelerator.accumulate(unet):
        loss = train_step(batch, vae, text_encoder, unet,
                          noise_scheduler, optimiser, accelerator)
        accelerator.backward(loss)
        torch.nn.utils.clip_grad_norm_(filter_lora_params(unet), 1.0)
        optimiser.step(); optimiser.zero_grad()
    if step % 250 == 0: validation_generate(...)
    if step % 500 == 0: save_lora_checkpoint(...)
```

**Expected training time on T4.** 1500 steps ≈ 1.0–1.5 h; 3000 steps ≈ 2.5–3.0 h; 5000 steps ≈ 3.5–4.5 h. Add 5–10 min for environment setup, 3–8 min for first-run model download (cached to Drive thereafter). **Plan 3000 steps as the default run.**

### 2.c Latent interpolation module

**Purpose.** Implement two interpolation pipelines (VAE-only and diffusion-conditioned) and the SLERP primitive.

**Mathematics of SLERP.** For two vectors `v0, v1` of equal dimension, with `Ω = arccos(<v0,v1>/(‖v0‖‖v1‖))`:

```
slerp(v0, v1, t) = sin((1-t)Ω)/sin(Ω) · v0  +  sin(tΩ)/sin(Ω) · v1.
```

Reference: Shoemake, K., *Animating Rotation with Quaternion Curves*, SIGGRAPH 1985. White (arXiv:1609.04468, 2016) extended this to generative-model latents and showed that **linear interpolation of vectors drawn from an isotropic Gaussian prior produces low-norm, low-likelihood samples**, whereas SLERP traces a geodesic on the prior shell. This is the standard justification used by DDIM (Song et al., ICLR 2021) and Diff-II (Wang et al., 2024).

**Edge cases that the implementation must handle.**

1. `cos(Ω) > 1 - 1e-6`: vectors near-parallel; fall back to LERP to avoid `1/sin(Ω) → ∞`.
2. `cos(Ω) < -1 + 1e-6`: antipodal vectors; SLERP is ill-defined (any great circle works); break ties by adding a tiny perturbation.
3. Either `v0` or `v1` has near-zero norm: fall back to LERP and emit a warning.
4. SLERP is performed **per-channel** flattened across spatial dims; the latent shape is `(4, H/8, W/8)`, which is reshaped to a single vector of length `4·(H/8)·(W/8) = 16384` for 512px or 4096 for 256px.

**Two pipelines.**

> **Pipeline C (VAE-only baseline).**
> 1. `z_A = VAE.encode(x_A).latent_dist.sample() * 0.18215`
> 2. `z_B = VAE.encode(x_B).latent_dist.sample() * 0.18215`
> 3. `z_α = slerp(z_A, z_B, α)` for `α ∈ {0.2, 0.4, 0.6, 0.8}`
> 4. `x_α = VAE.decode(z_α / 0.18215).sample`
>
> **Pipeline D (diffusion-conditioned).**
> 1. Same as C.1, C.2.
> 2. `z_α = slerp(z_A, z_B, α)` for `α ∈ {0.2, 0.4, 0.6, 0.8}`.
> 3. Pick a **strength timestep** `t* ∈ {200, 350, 500}` out of `T=1000`.
> 4. `z_t* = scheduler.add_noise(z_α, eps, t*)` with `eps ~ N(0,I)`.
> 5. Run DDIM denoising from `t*` down to 0 with the LoRA-fine-tuned U-Net, conditioned on the text prompt of the *target* defect class (or, for inter-class interpolation, the prompt obtained by interpolating the embeddings of the two endpoints; default is to use endpoint A's class).
> 6. `x_α = VAE.decode(z_0 / 0.18215).sample`.

**Why the strength timestep is the most important hyperparameter.** It controls the SDEdit-style trade-off between faithfulness to the SLERP starting point and realism under the diffusion prior. Meng et al. (ICLR 2022) and GeNIe (Koohpayegani et al., ECCV 2024) both treat this as the primary editing-strength axis. Empirically: `t* ≈ 200/1000 ≈ 0.2` gives light editing (mostly passes the SLERP through with minor cleanup); `t* ≈ 500/1000 ≈ 0.5` gives heavy editing (the prior dominates). **Recommended sweep: {200, 350, 500}** at α ∈ {0.5} initially, then expand the α grid for the chosen `t*`.

**0.18215 scaling factor.** This is the SD VAE's `scaling_factor` from its config; `latents` are stored on the scaled side throughout the pipeline. Forgetting this scaling produces washed-out reconstructions.

**Function signatures.**

```python
def vae_encode(
    vae: AutoencoderKL,
    images: torch.Tensor,             # (B, 3, H, W) in [-1, 1], fp16
    sample: bool = True,
) -> torch.Tensor:                    # (B, 4, H/8, W/8)
    """Encode images to scaled latents. Multiplies by vae.config.scaling_factor
    (0.18215 for SD)."""

def vae_decode(
    vae: AutoencoderKL,
    latents: torch.Tensor,            # scaled latents
) -> torch.Tensor:                    # (B, 3, H, W) in [-1, 1]
    """Inverse of vae_encode. Caller is responsible for clamping/denorm."""

def slerp(
    v0: torch.Tensor,
    v1: torch.Tensor,
    t: float | torch.Tensor,
    dot_threshold: float = 0.9995,
) -> torch.Tensor:
    """Spherical linear interpolation. Operates on the last dimension if
    inputs are batched. Falls back to LERP when |cos(Ω)| > dot_threshold
    or either input has zero norm. Reference: Shoemake (1985), White
    (arXiv:1609.04468)."""

def noise_latent(
    z: torch.Tensor,
    timestep: int,
    noise_scheduler: DDPMScheduler,
    generator: Optional[torch.Generator] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Returns (z_t, eps) where z_t = sqrt(alpha_bar_t) z + sqrt(1-alpha_bar_t) eps."""

def denoise_partial(
    z_t: torch.Tensor,
    t_start: int,
    pipeline: StableDiffusionPipeline,
    prompt: str,
    num_inference_steps: int = 50,
    guidance_scale: float = 7.5,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """Run DDIM denoising from t_start down to 0 using the
    LoRA-loaded pipeline. Uses classifier-free guidance with the given
    prompt vs unconditional embedding."""

def interpolate_pair_vae_only(
    img_A: torch.Tensor,
    img_B: torch.Tensor,
    alphas: list[float],
    vae: AutoencoderKL,
) -> list[torch.Tensor]: ...

def interpolate_pair_diffusion(
    img_A: torch.Tensor,
    img_B: torch.Tensor,
    alphas: list[float],
    t_strength: int,
    pipeline: StableDiffusionPipeline,
    prompt: str,
) -> list[torch.Tensor]: ...

def generate_interpolation_grid(
    pairs: list[tuple[pathlib.Path, pathlib.Path]],
    alphas: list[float],
    pipeline_name: Literal["vae_only", "diffusion"],
    out_dir: pathlib.Path,
    **pipeline_kwargs,
) -> pathlib.Path:
    """Generate a (n_pairs × n_alphas) grid for qualitative inspection."""
```

### 2.d Defect augmentation module

**Purpose.** Systematically generate the augmented training set, filter low-quality samples, and write out images with full provenance.

**Generation budget.** With K=5 real defects per defect class and 3 defect classes (`broken_large, broken_small, contamination`), the within-class pair count is `C(5,2) = 10` per class, ×3 = 30 pairs total. With α ∈ {0.2, 0.4, 0.6, 0.8} that yields 4 interpolations per pair = 120 candidate synthetic samples per pipeline. After CLIP filtering an expected pass-rate of ~60–80 % yields ~70–100 usable synthetic images, well in excess of the 60 (=3×20) requested in the brief.

**Provenance metadata** (one JSONL line per generated image):

```json
{"id": "syn_000017", "defect_class": "broken_large", "pipeline": "diffusion",
 "alpha": 0.4, "t_strength": 350, "seed": 42,
 "src_A": "test/broken_large/000.png", "src_B": "test/broken_large/004.png",
 "lora_ckpt": "outputs/lora/step_3000",
 "prompt": "a photo of a bottle with broken_large defect, industrial inspection",
 "clip_sim": 0.31, "defect_prob": 0.94, "fid_to_real_class": null,
 "wallclock_s": 4.7, "filter_pass": true}
```

**Filtering.** Two complementary filters:

1. **CLIP filter** (Radford et al., ICML 2021). Embed the synthetic image and the prompt `"a defective bottle, broken glass shards, industrial inspection photo"`; require cosine similarity ≥ 0.22. Embed also the prompt `"a clean, intact bottle"`; require similarity to that prompt to be *lower* by ≥ 0.02.
2. **Classifier-confidence filter.** Train a small auxiliary binary defect-vs-good ResNet-18 on all real bottle images (209 good + 63 defective) — this is the *only* place where the full bottle dataset is used outside the few-shot regime, and it is methodologically permitted because it does not see test labels for the multi-class task. Require synthetic samples to score ≥ 0.5 on the defect class. (See Wang et al., DA-Fusion, for an analogous classifier-confidence filter.)

The two filters are AND-combined; an `and_or: "and"` config flag allows the ablation "what if we don't filter?".

**Function signatures.**

```python
def generate_augmented_set(
    pairs: dict[str, list[tuple[pathlib.Path, pathlib.Path]]],
    alphas: list[float],
    pipeline_name: Literal["vae_only", "diffusion"],
    pipeline: Optional[StableDiffusionPipeline],
    vae: AutoencoderKL,
    out_dir: pathlib.Path,
    config: dict,
) -> pathlib.Path:
    """Iterate pairs × alphas, run the chosen pipeline, save images to
    out_dir/<defect_class>/<id>.png and append metadata to
    out_dir/metadata.jsonl. Returns out_dir."""

def filter_by_clip_score(
    images: list[pathlib.Path],
    prompt_pos: str,
    prompt_neg: Optional[str] = None,
    threshold_pos: float = 0.22,
    margin: float = 0.02,
    clip_model: str = "openai/clip-vit-base-patch32",
) -> list[bool]: ...

def filter_by_classifier_confidence(
    images: list[pathlib.Path],
    classifier: torch.nn.Module,
    threshold: float = 0.5,
    target_class_index: int = 1,
) -> list[bool]: ...

def save_with_metadata(
    images: list[torch.Tensor],
    meta_records: list[dict],
    out_dir: pathlib.Path,
    starting_id: int = 0,
) -> int: ...
```

### 2.e Few-shot classifier module

**Purpose.** Train and evaluate a 4-class ResNet-18 classifier (`broken_large, broken_small, contamination, good`) under the K=5 few-shot regime across the five experimental conditions × three seeds.

**Architecture.** `torchvision.models.resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)`; replace `model.fc` with `nn.Sequential(nn.Dropout(0.5), nn.Linear(512, 4))`. Input size 224×224. Optionally freeze all but `layer4` and `fc` for the first 10 epochs, then unfreeze (cosine schedule).

**Five conditions (rerun across all three seeds each).**

| ID | Condition | Training data per class |
|---|---|---|
| E0 | 5-real only | 5 real |
| E1 | 5-real + classical aug | 5 real, expanded by horizontal flip, ±15° rotation, colour jitter (0.2,0.2,0.2,0.05), random resized crop (0.85–1.0) |
| E2 | 5-real + 20 VAE-SLERP synthetic | 5 real + 20 synthetic from Pipeline C |
| E3 | 5-real + 20 diffusion-SLERP synthetic | 5 real + 20 synthetic from Pipeline D |
| E4 | 5-real + 20 classical aug + 20 diffusion-SLERP | 5 + 20 + 20 |

For the "good" class only 5 real are sampled from `train/good`; no synthetic augmentation is generated for "good" (the diffusion prior is fine-tuned on defects).

**Hyperparameters.** Optimiser: SGD, lr 1e-2 (head) / 1e-3 (backbone), momentum 0.9, weight decay 5e-4. Schedule: cosine annealing over 50 epochs, no warmup. Batch size 16 (sufficient given total set size of 20–80). Label smoothing 0.1. Early stopping on val macro-F1 with patience 10. Class-balanced sampling. The same hyperparameters are used across E0–E4 so any difference is attributable to the augmentation set; this is essential to the (c)-vs-(d) ablation.

**Function signatures.**

```python
def build_resnet18(num_classes: int = 4, pretrained: bool = True,
                   dropout: float = 0.5) -> torch.nn.Module: ...

def train_classifier(
    model: torch.nn.Module,
    train_loader: torch.utils.data.DataLoader,
    val_loader: torch.utils.data.DataLoader,
    epochs: int = 50,
    lr_head: float = 1e-2,
    lr_backbone: float = 1e-3,
    weight_decay: float = 5e-4,
    label_smoothing: float = 0.1,
    early_stop_patience: int = 10,
    device: str = "cuda",
) -> dict[str, float]:
    """Returns the metrics of the best-val-F1 epoch."""

def evaluate_classifier(
    model: torch.nn.Module,
    test_loader: torch.utils.data.DataLoader,
    class_names: list[str],
) -> dict:
    """Returns per-class precision/recall/F1, macro-F1, AUROC (OVR),
    confusion matrix."""

def run_seed(condition_id: str, seed: int, config: dict) -> dict: ...

def aggregate_results(per_seed_results: list[dict]) -> dict:
    """Mean ± std across seeds, plus raw values for paired tests."""
```

### 2.f Evaluation module

**Classification metrics.** Per-class precision, recall, F1; macro-F1; AUROC computed one-vs-rest and macro-averaged; full confusion matrix; balanced accuracy. All implemented via `sklearn.metrics`. Reported as **mean ± std across 3 seeds**.

**Statistical testing.** Pairwise comparisons (E0 vs E3, E1 vs E3, E2 vs E3 — the (c)-vs-(d) ablation, E3 vs E4) use the **paired Wilcoxon signed-rank test** at the per-seed level (n=3 is small, but pairing increases power). Effect size: Cohen's d on paired differences. **The brief is honest about this**: with n=3 seeds Wilcoxon's smallest reportable p-value is ~0.25; the project should pre-register expected directions and report the *raw paired differences* alongside any p-value. If feasible, expand to 5 seeds.

**Generation quality metrics.**

- **FID** via `clean-fid` (Parmar et al., CVPR 2022; pip-installable, pure-PyTorch, T4-compatible at ~1–2 GB VRAM). Computed three ways: (i) FID between real defects and synthetic defects (per defect class, then averaged); (ii) FID between real defects of class A and synthetic of class A (intra-class fidelity); (iii) FID between two halves of real defects to establish a *floor* (since 60 images is too few for stable FID, this floor is high — flag this honestly in the paper; KID is an alternative for small samples and should be co-reported).
- **CLIP similarity** between synthetic image and target prompt, via `openai/clip-vit-base-patch32`.
- **Qualitative grid**: for each defect class, a (n_pairs × n_alphas) grid showing endpoint A, α=0.2, 0.4, 0.6, 0.8, endpoint B; both pipelines side by side. Two such grids — one for the "good" cases, one for the failure cases.

**Per-class analysis.** A heat-map of "F1 improvement of E3 over E0" by defect class identifies which classes benefit. Hypothesis: classes with high intra-class variability (`broken_large`) benefit most; classes with low variability (`contamination`) benefit least or are hurt.

**Function signatures.**

```python
def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray,
    class_names: list[str],
) -> dict: ...

def compute_fid(
    real_dir: pathlib.Path,
    synth_dir: pathlib.Path,
    mode: Literal["clean", "legacy_pytorch"] = "clean",
    device: str = "cuda",
) -> float:
    """Wrapper over clean_fid.fid.compute_fid."""

def compute_clip_similarity(
    images: list[pathlib.Path],
    prompts: list[str],
    model_name: str = "openai/clip-vit-base-patch32",
) -> np.ndarray: ...

def build_qualitative_grid(
    pairs: list[tuple[pathlib.Path, pathlib.Path]],
    alphas: list[float],
    out_path: pathlib.Path,
    pipeline_outputs: dict[str, list[pathlib.Path]],
) -> None: ...

def statistical_test(
    a: list[float], b: list[float],
    test: Literal["wilcoxon", "paired_t"] = "wilcoxon",
) -> dict[str, float]:
    """Returns {'statistic': ..., 'pvalue': ..., 'cohens_d': ...,
    'mean_diff': ..., 'n': ...}."""
```

### 2.g Integration and orchestration module

**Configuration.** A single YAML with all hyperparameters; `omegaconf` or `pydantic` for parsing; CLI overrides via `argparse` or `hydra`. Example:

```yaml
seed: 42
data:
  category: bottle
  resolution_diffusion: 512
  resolution_classifier: 224
  K_shot: 5
  val_per_class: 3
diffusion:
  base_model: Manojb/stable-diffusion-2-1-base
  rank: 8
  alpha: 8
  lr: 1.0e-4
  steps: 3000
  batch_size: 1
  grad_accum: 4
  precision: fp16
interpolation:
  alphas: [0.2, 0.4, 0.6, 0.8]
  t_strength: 350
  guidance_scale: 7.5
filtering:
  clip_threshold: 0.22
  defect_prob_threshold: 0.5
classifier:
  arch: resnet18
  epochs: 50
  lr_head: 1.0e-2
  lr_backbone: 1.0e-3
  weight_decay: 5.0e-4
  label_smoothing: 0.1
experiment:
  conditions: [E0, E1, E2, E3, E4]
  seeds: [42, 123, 2024]
```

**Seeding.** A single `set_all_seeds` sets `random.seed`, `numpy.random.seed`, `torch.manual_seed`, `torch.cuda.manual_seed_all`, sets `torch.backends.cudnn.deterministic=True` and `benchmark=False`, and `os.environ["PYTHONHASHSEED"]`. Per-DataLoader `generator` and `worker_init_fn` are set to make shuffling deterministic.

**Logging.** CSV logger (built-in Python `csv` module) for portability; optional Weights & Biases via `wandb` (free tier, anonymous mode acceptable for student use).

**Reproducibility.** `requirements.txt` with the pinned versions in §2.b plus the data and classifier dependencies; a `Makefile` with `make data | lora | gen | clf | eval | paper`; a `README.md` with the exact 5-step Colab procedure. The repo includes a `manifest.json` written at the start of every run capturing git SHA, GPU model, CUDA driver, Python version, package versions, config hash.

**Function signatures.**

```python
def load_config(path: pathlib.Path) -> dict: ...
def set_all_seeds(seed: int) -> None: ...
def run_full_pipeline(cfg: dict) -> None: ...
def log_metrics(metrics: dict, step: int, csv_path: pathlib.Path,
                wandb_run: Optional["wandb.Run"] = None) -> None: ...
```

---

## 3. Hour-by-hour development schedule across 3 days

The schedule assumes ~24 hours of actual work spread over 3 calendar days (8 working hours/day, sleep and meals between sessions). Every block lists task, deliverable, success check, and fallback. Colab-specific guard rails (Drive checkpointing, session-cap discipline) are baked in. **The schedule is built around the corrected estimate that LoRA training takes ~3 h, not 1 h.**

### Day 1 — Environment, data, and LoRA training (~8 h)

| Time | Task | Deliverable | Success check | Fallback |
|---|---|---|---|---|
| 0:00–0:45 | Provision Drive folder structure (`hf_cache`, `outputs`, `data`); `pip install` pinned dependencies in a fresh Colab; set `HF_HOME` to Drive; `nvidia-smi` confirms T4 with ≥ 14 GB free | Working Colab with Drive mount, GPU, libs | `import diffusers, peft, torch; print(versions)` matches `requirements.txt`; `nvidia-smi` shows T4 | If no T4 today, switch to Kaggle (T4×2, 30 h/week) |
| 0:45–1:30 | Implement `src/data/download.py`, `mvtec.py`; download MVTec AD (~5 GB → Drive); parse bottle category; write `verify_no_leakage` test | `data/bottle/...` populated; counts logged | `assert len(train_good)==209 and len(test_defective)==63`; per-defect counts written to log | HF mirror `Voxel51/mvtec-ad`; IEEE DataPort DOI 10.21227/facx-1j76 |
| 1:30–2:00 | Implement `build_few_shot_split`; generate splits for seeds {42, 123, 2024}; pickle to Drive | Three split JSONs | Disjoint sets; per-class counts equal K | — |
| 2:00–2:30 | Implement `src/data/transforms.py` and dataset classes; visualise 16-image grids of train and few-shot samples in `notebooks/01_inspect_data.ipynb` | Inspection notebook | Eyeball: grids show actual defects; SD-normalised tensors are in [-1,1] | — |
| 2:30–3:30 | Implement `src/diffusion/lora.py` (`setup_lora_unet`, `train_step`, `validation_generate`); dry-run 50 steps on 1 image to verify pipeline | Dry-run loss curve | Loss ∈ [0.05, 0.2], no NaN, validation image is not all-black | If black images: enable `ATTN_PRECISION=fp16`, switch to SDPA explicitly, retry |
| 3:30–4:00 | Pre-cache SD 2.1-base fp16 weights to Drive; cold-restart runtime to confirm loading from cache works | `~/drive/MyDrive/hf_cache/models--stabilityai--stable-diffusion-2-1-base/...` | Second load < 60 s | — |
| **4:00 — checkpoint:** all infrastructure works, training is ready to launch. Pause and validate. | | | | |
| 4:00–7:30 | **Launch full LoRA training: 3000 steps** (~2.5–3 h). Monitor via validation grids every 250 steps; spot-check every 30 min | LoRA adapter at `outputs/lora/step_3000` (~10 MB) | Training loss decreases monotonically (smoothed); validation grids show progressive defect-like features by step 1000 and convergence by 2000 | If loss > 0.2 at step 1000: bump rank to 16, lr to 5e-5, restart from step 0; if NaN: confirm fp16-attention fix |
| 7:30–8:00 | Save final LoRA + manifest; commit to Drive; smoke-test reload + generate 4 images per defect class | Final checkpoint + per-class validation images | Generations are visibly defective bottles (not blank, not random noise) | Roll back to step-2000 checkpoint if step 3000 has degraded |

### Day 2 — Interpolation, generation, and classifier baselines (~8 h)

| Time | Task | Deliverable | Success check | Fallback |
|---|---|---|---|---|
| 0:00–1:00 | Implement `src/interpolation/slerp.py` with edge-case unit tests (parallel, antipodal, zero-norm); reproduce White (2016) Figure 2 on synthetic Gaussian latents | Passing `pytest` + diagnostic plot | All edge cases handled without `nan`/`inf` | — |
| 1:00–2:00 | Implement Pipeline C (VAE-only); generate the full 30-pair × 4-α grid; save with metadata; eyeball output | `outputs/synthetic/vae_only/` (~120 PNGs) | Reconstructions of α=0 and α=1 are near-identical to inputs (PSNR > 30 dB); intermediate α samples are recognisable bottles | If reconstruction PSNR < 25 dB at 256: revert to 512 |
| 2:00–4:00 | Implement Pipeline D (diffusion-conditioned); first run with `t_strength = 350, α = 0.5` only (12 images); inspect; pick the visually best `t_strength` from {200, 350, 500} via 6-image mini-sweep | Strength-timestep decision logged | Visual inspection: defect appears coherent, not over-smoothed (high `t*`) or under-edited (low `t*`) | Default to `t*=350` |
| 4:00–5:00 | Run full Pipeline D generation (30 pairs × 4 α = 120 images); save with metadata | `outputs/synthetic/diffusion/` | All metadata records valid; no missing files | — |
| 5:00–5:45 | Train auxiliary defect-vs-good ResNet-18 on full bottle (209 good + 63 defective); CLIP-filter and classifier-filter both pipelines; log pass/fail counts | `outputs/synthetic/*/filtered.json` | ≥ 60 % pass rate on Pipeline D; ≥ 30 % on Pipeline C | If pass rate < 30 %: relax thresholds; document in paper |
| **5:45 — checkpoint:** synthetic data is generated and quality-controlled. Pause. | | | | |
| 5:45–7:00 | Implement `src/classifier/`; run **conditions E0, E1** for **all 3 seeds** (~6 quick runs at ~10 min each = 60 min) | `outputs/runs/E{0,1}/seed{42,123,2024}/metrics.json` | Macro-F1 numbers logged; sanity-check: E1 (classical aug) usually > E0 | — |
| 7:00–8:00 | Run **conditions E2, E3** for all 3 seeds (~6 runs × 10 min = 60 min) | `outputs/runs/E{2,3}/...` | E3 > E2 expected (the crucial ablation); if reversed, this is itself a publishable finding — log carefully | — |

### Day 3 — Final condition, evaluation, and paper (~8 h)

| Time | Task | Deliverable | Success check | Fallback |
|---|---|---|---|---|
| 0:00–0:45 | Run **condition E4** (5-real + classical + diffusion-SLERP) × 3 seeds | `outputs/runs/E4/...` | Completed without errors | — |
| 0:45–2:00 | Implement `src/eval/`: metrics, FID via clean-fid, CLIP similarity, statistical tests; produce final results table and aggregated CSV | `outputs/results.csv`, `outputs/stats.json` | All conditions × seeds rolled up; paired Wilcoxon computed; effect sizes reported | If FID is unstable due to small N: also report KID and document caveat |
| 2:00–3:00 | Build all paper figures: (i) qualitative interpolation grid (Pipeline C vs D side-by-side); (ii) macro-F1 bar chart with error bars across conditions; (iii) per-class F1 heatmap; (iv) FID/CLIP scatter; (v) failure-case panel | `paper/figs/*.pdf` | Figures readable at 50 % zoom; legends complete | — |
| **3:00 — checkpoint:** all results frozen. From here, no more experiments — only writing. | | | | |
| 3:00–4:30 | Draft Introduction + Related Work (use the bibliography in §5.6 below) | `paper/sections/01_intro.tex`, `02_related.tex` | Each section ≤ 1 col + 0.5 col | — |
| 4:30–6:00 | Draft Method + Experiments | `paper/sections/03_method.tex`, `04_experiments.tex` | Method section is reproducible from text alone | — |
| 6:00–7:00 | Draft Results + Discussion + Conclusion + Abstract (last) | Full draft | All hypotheses (RQ1, RQ2, RQ3) addressed | — |
| 7:00–7:30 | Final pass: enforce bibliography format; ensure every claim is cited; verify reproducibility README | Paper PDF + repo tag `v1.0` | Build succeeds; README commands replicate end-to-end | — |
| 7:30–8:00 | Buffer for the inevitable last-mile bug | Submission package | — | — |

**Persistent Colab risks across the whole 3-day window.**

1. *Idle disconnect at ~90 min* → click a cell every 80 min when training is running; do not rely on aggressive auto-keep-alive scripts (Google ToS).
2. *12-hour session cap* → never plan a single block > 4 h; checkpoint every 500 steps to Drive; the `train.py` script must support `--resume_from_checkpoint`.
3. *Free-tier T4 denial* → keep a Kaggle notebook (T4×2, 30 h/week) as a hot fallback; the entire codebase must run on either platform with no path changes other than the Drive mount.
4. *Disk fill* → the SD 2.1-base fp16 cache (~5 GB) + LoRA checkpoints + 240 synthetic images is well within Drive's free 15 GB, but the ephemeral `/content` disk fills quickly when generating; symlink large outputs straight to Drive.
5. *Library version drift* → `pip install -U` in the first cell every session, since Colab's pre-installed `diffusers` is often 2+ minor versions behind.

---

## 4. Product Requirements Document

### 4.1 Document metadata

| | |
|---|---|
| Title | Diffusion Latent Interpolation for Defect Augmentation in Few-Shot Industrial Inspection — PRD |
| Version | 1.0 |
| Author | DASE 3156 student (solo) |
| Date | 27 April 2026 |
| Status | Approved for execution |
| Review cadence | At the end of each project day |

### 4.2 Executive summary

The project delivers code and a conference-format paper investigating whether a geodesic interpolation operator (SLERP) between two fine-tuned-VAE latents of real defect images, refined by partial denoising under a category-specific LoRA-adapted SD 2.1-base U-Net, produces synthetic defects useful as augmentation for a 5-shot ResNet-18 classifier on MVTec AD/bottle. The critical ablation is "interpolation alone" vs. "interpolation + diffusion prior", isolating the contribution of the learned prior. The project executes on Google Colab free tier in 3 days.

### 4.3 Project scope

- **In scope.** As §1.3 above.
- **Out of scope.** As §1.3 above.
- **Deferred.** As §1.3 above.

### 4.4 Stakeholders and assumptions

**Stakeholders.** The course instructor and TAs (graders, primary audience), the student (sole executor), the broader ML/CV research community (paper readership). **Assumptions.** Colab T4 GPU available within ±1 day of plan; network access to HuggingFace and the MVTec server; Drive has ≥ 15 GB free; Python 3.10–3.11 available; the student has prior PyTorch and diffusers familiarity.

### 4.5 Functional requirements

| ID | Requirement | Acceptance criterion | Priority | Depends on |
|---|---|---|---|---|
| FR-001 | Download MVTec AD and parse bottle | `verify_no_leakage` passes; counts logged | Must | — |
| FR-002 | Build K=5 few-shot splits for seeds {42,123,2024} | Three reproducible JSONs | Must | FR-001 |
| FR-003 | Fine-tune SD 2.1-base via LoRA on bottle defects | LoRA checkpoint produces visibly defective bottles | Must | FR-001 |
| FR-004 | Implement and unit-test SLERP including edge cases | All edge-case tests pass | Must | — |
| FR-005 | Implement Pipeline C (VAE-only SLERP) | 120 images saved with provenance | Must | FR-003 |
| FR-006 | Implement Pipeline D (diffusion-conditioned SLERP) | 120 images saved with provenance | Must | FR-003 |
| FR-007 | CLIP and classifier filtering of synthetic | `filtered.json` per pipeline | Must | FR-005, FR-006 |
| FR-008 | Train and evaluate ResNet-18 in conditions E0–E4 × 3 seeds | 15 metrics.json files | Must | FR-002, FR-007 |
| FR-009 | Compute FID, CLIP, KID for synthetic vs real | `quality_metrics.json` | Should | FR-007 |
| FR-010 | Statistical tests (paired Wilcoxon) for pre-registered comparisons | `stats.json` | Must | FR-008 |
| FR-011 | Produce all paper figures (5+) | `paper/figs/*.pdf` | Must | FR-008–FR-010 |
| FR-012 | Reproducibility manifest captured per run | `manifest.json` | Should | — |
| FR-013 | End-to-end Make-driven build (`make all`) | One-command replication | Could | All |
| FR-014 | W&B logging | Optional W&B run | Could | — |

### 4.6 Non-functional requirements

| Class | Requirement |
|---|---|
| Performance | Single LoRA training run ≤ 4 h on Colab T4 free tier (3000 steps); generation of 240 synthetic images ≤ 1 h; classifier run ≤ 15 min per seed/condition |
| Memory | All operations run within 15 GB VRAM; peak host RAM ≤ 12 GB |
| Reproducibility | Pinned dependencies; deterministic seeds; per-run `manifest.json`; bit-identical results not required (CUDA non-determinism in cuDNN convolutions tolerated) |
| Code quality | PEP 8 (`ruff`), type hints on all public functions, NumPy-style docstrings, `pytest` for the SLERP and dataset modules |
| Robustness | Resumable training; graceful handling of Drive disconnects |
| Licence compliance | MVTec AD CC BY-NC-SA 4.0 honoured; SD 2.1-base CreativeML Open RAIL++-M honoured; no public redistribution of generated images |

### 4.7 Data requirements

The project uses MVTec AD's bottle category exclusively. Total dataset ~5 GB; bottle subset ~140 MB. **Licence is CC BY-NC-SA 4.0 (non-commercial research only)**, quoted from the MVTec page: *"The data is released under the Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International License (CC BY-NC-SA 4.0). In particular, it is not allowed to use the dataset for commercial purposes."* This restricts the project to academic course use; all derived synthetic images inherit ShareAlike obligations and are kept private. Citation: Bergmann, P., Fauser, M., Sattlegger, D., & Steger, C. (2019), *MVTec AD — A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection*, CVPR 2019; extended journal version in IJCV 129:1038–1059, 2021.

### 4.8 Technical architecture

The data flow is linear with one branch:

```
MVTec AD bottle → preprocess → [defect images] ──┬─→ LoRA fine-tune SD 2.1-base
                                                 │      │
                                                 │      ▼
                                                 │   LoRA-adapted UNet + frozen VAE
                                                 │      │
                                                 │      ▼
                                                 ├─→ [Pipeline C] VAE encode → SLERP → VAE decode
                                                 │
                                                 └─→ [Pipeline D] VAE encode → SLERP → noise(t*) → partial denoise → VAE decode
                                                                                                                        │
                                                                                                                        ▼
                                                                                                              CLIP + classifier filter
                                                                                                                        │
                                                                                                                        ▼
                          5 real per class                                                              ResNet-18 (E0–E4 × 3 seeds)
                          ─────────────────────────────────────────────────────────────────────────────────────►       │
                                                                                                                        ▼
                                                                                                            Macro-F1, AUROC, confusion
                                                                                                                        │
                                                                                                                        ▼
                                                                                                            FID, CLIP, paired Wilcoxon
```

**Model architecture diagrams (textual).** SD 2.1-base U-Net is the standard SD 2.x design: 4 down-blocks with channel multipliers (1, 2, 4, 4), each containing 2 ResNet blocks; cross-attention transformer blocks at resolutions 8/16/32 (i.e., not at 64); a mid-block with one ResNet + one transformer + one ResNet; symmetric up-path with skip connections. ~865 M parameters. The text encoder is OpenCLIP ViT-H/14, output `[B, 77, 1024]`. The VAE is the SD AutoencoderKL with 8× spatial downsampling and 4 latent channels, ~84 M parameters. LoRA adapters of rank 8 are inserted at `to_q, to_k, to_v, to_out.0` of every attention block (32 blocks × 2 attention layers × 4 projections = 256 LoRA-adapted projections); trainable parameter count ≈ 0.8 M (~0.1 % of total).

ResNet-18 follows the standard `torchvision` design: 4 stages of (2, 2, 2, 2) BasicBlocks, channel widths (64, 128, 256, 512), final FC replaced by a Dropout(0.5) → Linear(512, 4) head. ImageNet-pretrained.

### 4.9 Experimental protocol

**Hypotheses** (pre-registered):

- **H1 (RQ1).** E3 macro-F1 > E0 macro-F1 by ≥ 5 pp on average across 3 seeds.
- **H2 (RQ2).** E3 macro-F1 > E2 macro-F1 by ≥ 2 pp on average across 3 seeds (the (c)-vs-(d) ablation).
- **H3 (RQ3).** Pipeline-D images attain CLIP similarity ≥ 0.25 to the prompt `"a defective bottle"` and FID(D, real) ≤ 1.5 × FID(real-half-1, real-half-2).

**Conditions.** E0 (no-aug), E1 (classical-aug), E2 (VAE-SLERP), E3 (diffusion-SLERP), E4 (classical + diffusion-SLERP).

**Controls.** Same hyperparameters across conditions; same train/val/test splits per seed; same evaluation pipeline; same auxiliary defect-vs-good filter.

**Sample sizes.** K=5 real defects per defect class (4 classes including "good") × 3 seeds = 12 cases per condition for the few-shot training set. Test set is the remainder of MVTec test (~58 defective + 17 good = ~75 images per seed, after 3 are reserved per class for validation).

**Statistical tests.** Paired Wilcoxon signed-rank between conditions on macro-F1 and per-class F1, at the seed level. Effect size: Cohen's d on paired differences. The project will *also* report raw paired differences with their seed identities — this is more informative than the p-value at n = 3 and is consistent with NeurIPS-style reproducibility checklists.

### 4.10 Acceptance criteria for project completion

The project is "done" when **(1)** all 15 ResNet-18 runs (5 conditions × 3 seeds) have completed and produced valid metrics JSONs; **(2)** all FRs labelled "Must" are met; **(3)** the paper builds end-to-end with all figures rendered; **(4)** the repository is reproducible from a clean Colab via the documented `make` targets; **(5)** the paired-Wilcoxon table for E3-vs-E2 and E3-vs-E0 is included in the paper, regardless of sign.

### 4.11 Risk matrix

| Risk | Likelihood | Impact | Score | Mitigation (cf. §1.4) |
|---|---|---|---|---|
| R2 fp16 NaN on SD 2.1 | High (4) | Critical (5) | 20 | SDPA + `ATTN_PRECISION=fp16` |
| R10 1-h estimate wrong | Certain (5) | Schedule (3) | 15 | Budget 3–4 h per run |
| R6 No T4 today | Medium (3) | Critical (5) | 15 | Kaggle fallback |
| R5 Classifier overfits | Very high (5) | Inherent (3) | 15 | Strong regularisation, early stopping |
| R7 Session timeout | Medium (3) | High (4) | 12 | Resumable training |
| R4 SLERP drift to "good" | High (4) | High (3) | 12 | CLIP + classifier filtering |
| R12 Power at n=3 | High (4) | Medium (3) | 12 | Pre-register, report effect size |
| R1 LoRA divergence | Medium (3) | High (4) | 12 | Standard HF config; rank/lr fallback |
| R11 MVTec download fails | Low–Med (2) | High (4) | 8 | HF / IEEE DataPort mirrors |
| R3 VAE poor on glass | Medium (3) | Medium (2) | 6 | 256-px fallback |
| R8 Idle disconnect | Medium (3) | Medium (2) | 6 | Manual cell click |
| R9 Lib drift | Medium (3) | High (3) | 9 | Pinned versions |
| R13 Licence | Low (1) | Medium (2) | 2 | Flag in paper, do not redistribute |

### 4.12 Glossary

| Term | Definition |
|---|---|
| Latent Diffusion Model (LDM) | Diffusion model that operates in a learned VAE latent space (Rombach et al., CVPR 2022). |
| LoRA | Low-Rank Adaptation (Hu et al., ICLR 2022): low-rank residual matrices on weight tensors enabling parameter-efficient fine-tuning. |
| SLERP | Spherical Linear Interpolation (Shoemake, SIGGRAPH 1985); great-circle interpolation between two unit vectors. |
| SDEdit | Stochastic Differential Editing (Meng et al., ICLR 2022); noise-then-denoise image editing. |
| K-shot | Few-shot setting with K labelled examples per class. |
| Macro-F1 | Unweighted mean of per-class F1; appropriate for imbalanced multi-class. |
| AUROC (OVR) | One-vs-rest macro-averaged area under the ROC curve. |
| FID | Fréchet Inception Distance; here computed via clean-fid (Parmar et al., CVPR 2022). |
| Strength timestep `t*` | The DDIM timestep at which SDEdit-style noise is injected before partial denoising; controls editing strength. |
| ε-prediction / v-prediction | Two diffusion training objectives; SD 2.1-base uses ε, SD 2.1 (768) uses v. |

### 4.13 References

See §5.6 below; the same list serves both the PRD and the paper.

---

## 5. Paper outline (ICCV/CVPR/WACV format)

### 5.1 Title options

1. *Defects on a Sphere: Diffusion-Latent SLERP for Few-Shot Industrial Inspection.*
2. *Geodesic Defect Augmentation: Spherical Latent Interpolation under a Diffusion Prior.*
3. *Between Two Defects: Latent Interpolation for 5-Shot MVTec Classification.*
4. *Is the Geodesic Enough? Disentangling Interpolation from the Diffusion Prior in Defect Augmentation.*

### 5.2 Abstract (200-word target draft)

> Industrial defect classification with only a handful of labelled examples per defect class remains a brittle setting, despite the saturation of unsupervised anomaly detection on benchmarks such as MVTec AD. Existing diffusion-based defect generators (AnomalyDiffusion, DualAnoDiff, DefectFill) synthesise new samples via spatial conditioning or inpainting but do not exploit *geodesic interpolation between two real defects*. We investigate whether spherical linear interpolation (SLERP) between the VAE-encoded latents of two real defect images, refined by partial denoising under a category-specific LoRA-adapted Stable Diffusion 2.1-base, produces useful augmentation for a 5-shot ResNet-18 classifier on the MVTec AD bottle category. Five conditions are compared across three random seeds: no augmentation, classical augmentation, VAE-only SLERP, diffusion-conditioned SLERP, and a combined regime. The critical ablation isolates the contribution of the diffusion prior. We report macro-F1, per-class F1, AUROC, generation-quality (FID, CLIP) and paired Wilcoxon tests. Our main finding [pending experiment] is whether the diffusion prior contributes ≥ 2 pp macro-F1 above a pure VAE-SLERP baseline, addressing a question that has not been isolated in prior diffusion-augmentation work.

### 5.3 Section structure

**1. Introduction.** Open with the "saturation paradox": MVTec AD detection is saturated (PatchCore 99.1, Dinomaly 99.6 image-AUROC) yet few-shot defect *classification* still has wide variance across categories (DFMGAN 56–63 % on bottle, AnomalyDiffusion 90–95 %, DefectFill 97 %). Frame the gap. State the hypothesis. Enumerate three contributions: (i) the first SLERP-based latent interpolator for defect augmentation under a fine-tuned diffusion prior; (ii) a clean (c)-vs-(d) ablation isolating the prior from the geodesic; (iii) a 3-seed pre-registered evaluation on MVTec AD bottle showing [result]. One teaser figure: an interpolation grid showing α ∈ {0, 0.2, 0.4, 0.6, 0.8, 1} for one defect pair under both pipelines.

**2. Related work.** Three subsections. (2.1) *Diffusion-based augmentation for classification* — DA-Fusion, DiffuseMix, Diff-Mix, GeNIe, ALIA, Diff-II, DIAGen; emphasise that Diff-II is the closest in spirit but operates on natural fine-grained datasets, not industrial defects. (2.2) *Latent interpolation in diffusion* — DDIM, Diffusion Autoencoders, NoiseDiffusion; cite Shoemake (1985) and White (2016) for the SLERP rationale. (2.3) *Generative augmentation for MVTec AD* — DFMGAN, AnomalyDiffusion, DualAnoDiff, DefectFill, RealNet, AnoGen; explicit statement that none uses a between-defects geodesic.

**3. Method.** Subsections: (3.1) *Problem setup* (5-shot multi-class, MVTec bottle, evaluation metrics). (3.2) *LoRA fine-tuning of SD 2.1-base* (architecture choices, target modules, hyperparameters). (3.3) *Pipeline C: VAE-only SLERP* (encode → SLERP → decode). (3.4) *Pipeline D: diffusion-conditioned SLERP* (encode → SLERP → SDEdit-noise at t* → partial denoise → decode). (3.5) *Filtering* (CLIP + classifier). (3.6) *SLERP, edge cases, and the parallel/antipodal fallback.* Two figures: a method overview diagram, and a "what t* does" panel showing α = 0.5 at t* ∈ {200, 350, 500, 700}.

**4. Experiments.** (4.1) *Dataset and splits.* (4.2) *Implementation details* — full hyperparameters (rank 8, α 8, lr 1e-4, 3000 steps, fp16 + SDPA on Colab T4 free tier; explicit honest note that training takes ~3 h, not "1 h" as some prior tutorials suggest). (4.3) *Conditions* (E0–E4). (4.4) *Metrics and statistical tests.* (4.5) *Generation-quality protocol* (FID via clean-fid, CLIP via ViT-B/32).

**5. Results.** (5.1) *Main classification table* — 5 conditions × 3 seeds, mean ± std macro-F1, AUROC, per-class F1; bold the winner per metric. (5.2) *(c)-vs-(d) ablation* — paired Wilcoxon, effect sizes, raw seed-paired diffs. (5.3) *Generation quality* — FID, KID, CLIP, with the floor-FID for context. (5.4) *Per-class analysis* — heatmap of which defects benefit. (5.5) *Failure cases* — qualitative grid of CLIP-rejected samples; analysis of common failure modes (drift to "good", over-smoothing at high t*, hallucinated extra bottles).

**6. Discussion.** What does the (c)-vs-(d) result imply for the broader diffusion-augmentation literature? If pipeline D wins by a comfortable margin, the diffusion prior contributes more than the geodesic alone — concordant with He et al. (ICLR 2023) and DA-Fusion. If they tie, the geodesic does most of the work, suggesting cheaper VAE-only augmentation could close most of the gap on industrial data. Limitations: single category, n=3 seeds, MVTec licence prevents commercial deployment, no MVTec-FS comparison.

**7. Conclusion.** One paragraph: restate the question, the answer, the surprise (if any), the next experiment.

### 5.4 Figures and tables

| ID | Type | Content |
|---|---|---|
| F1 | Teaser | Single-row interpolation grid (α ∈ {0,…,1}) with both pipelines stacked |
| F2 | Method | Pipeline-C and Pipeline-D block diagram |
| F3 | Qualitative | Full grid of all 30 pairs × 4 α, both pipelines, defect class colour-coded |
| F4 | Quant | Macro-F1 bar chart with error bars, 5 conditions |
| F5 | Quant | Per-class F1 heatmap (defect class × condition) |
| F6 | Quant | FID-vs-CLIP scatter, with Real-Real and Real-Synthetic points |
| F7 | Failure | Six rejected samples with CLIP / classifier scores annotated |
| T1 | Main | Macro-F1, AUROC, per-class F1 (mean ± std, 3 seeds, 5 conditions) |
| T2 | Ablation | Paired diffs and Wilcoxon p-values for E3-E0, E3-E1, E3-E2, E4-E3 |
| T3 | Quality | FID, KID, CLIP for both pipelines + real-real floor |
| T4 | Hyperparameters | Full LoRA + classifier configs (for reproducibility) |

### 5.5 Claims and how each is supported

- *"Diffusion-conditioned SLERP improves few-shot defect classification."* — Supported by T1 + paired Wilcoxon vs E0 in T2.
- *"The diffusion prior contributes beyond pure latent SLERP."* — Supported by T2 line E3 vs E2.
- *"Generated defects are realistic."* — Supported by T3 and F3.
- *"Failure modes are predictable and filterable."* — Supported by F7 + filtering pass-rates in §4.5.

### 5.6 Citation list (expected references)

**Diffusion augmentation for classification.**
- Trabucco, B., Doherty, K., Gurinas, M., & Salakhutdinov, R. (2023). *Effective Data Augmentation With Diffusion Models* (DA-Fusion). arXiv:2302.07944.
- Azizi, S., Kornblith, S., Saharia, C., Norouzi, M., & Fleet, D. J. (2023). *Synthetic Data from Diffusion Models Improves ImageNet Classification.* TMLR; arXiv:2304.08466.
- He, R. et al. (2023). *Is synthetic data from generative models ready for image recognition?* ICLR 2023; arXiv:2210.07574.
- Dunlap, L. et al. (2023). *ALIA.* NeurIPS 2023; arXiv:2305.16289.
- Islam, K. et al. (2024). *DiffuseMix.* CVPR 2024; arXiv:2405.14881.
- Wang, Z. et al. (2024). *Diff-Mix.* CVPR 2024; arXiv:2403.19600.
- Koohpayegani, S. A. et al. (2024). *GeNIe.* ECCV 2024; arXiv:2312.02548.
- Wang, B. et al. (2024). *Inversion Circle Interpolation (Diff-II).* arXiv:2408.16266.
- Lin, T. et al. (2024). *DIAGen.* GCPR 2024; arXiv:2408.14584.

**Latent interpolation, inversion, editing.**
- Meng, C. et al. (2022). *SDEdit.* ICLR 2022; arXiv:2108.01073.
- Preechakul, K. et al. (2022). *Diffusion Autoencoders.* CVPR 2022; arXiv:2111.15640.
- Song, J., Meng, C., & Ermon, S. (2021). *DDIM.* ICLR 2021; arXiv:2010.02502.
- Hertz, A. et al. (2023). *Prompt-to-Prompt.* ICLR 2023; arXiv:2208.01626.
- Mokady, R. et al. (2023). *Null-Text Inversion.* CVPR 2023; arXiv:2211.09794.
- Brooks, T. et al. (2023). *InstructPix2Pix.* CVPR 2023; arXiv:2211.09800.
- Shoemake, K. (1985). *Animating Rotation with Quaternion Curves.* SIGGRAPH 1985.
- White, T. (2016). *Sampling Generative Networks.* arXiv:1609.04468.
- Zheng, P. et al. (2024). *NoiseDiffusion.* ICML 2024; arXiv:2403.08840.

**MVTec AD generative augmentation.**
- Hu, T. et al. (2024). *AnomalyDiffusion.* AAAI 2024; arXiv:2312.05767.
- Duan, Y. et al. (2023). *DFMGAN.* AAAI 2023; arXiv:2303.02389.
- Zhang, X., Xu, M., & Zhou, X. (2024). *RealNet.* CVPR 2024; arXiv:2403.05897.
- Jin, Y. et al. (2025). *DualAnoDiff.* CVPR 2025; arXiv:2408.13509.
- Song, J. et al. (2025). *DefectFill.* CVPR 2025; arXiv:2503.13985.
- Gui, G. et al. (2024). *AnoGen.* ECCV 2024.
- He, H. et al. (2024). *DiAD.* AAAI 2024; arXiv:2312.06607.
- Zhang, H. et al. (2025). *DiffusionAD.* TPAMI; arXiv:2303.08730.
- Chen, Q. et al. (2024). *GLASS.* ECCV 2024; arXiv:2407.09359.

**MVTec AD baselines.**
- Bergmann, P., Fauser, M., Sattlegger, D., & Steger, C. (2019). *MVTec AD.* CVPR 2019.
- Bergmann, P. et al. (2021). *The MVTec Anomaly Detection Dataset.* IJCV 129:1038–1059.
- Roth, K. et al. (2022). *PatchCore.* CVPR 2022; arXiv:2106.08265.
- Liu, Z. et al. (2023). *SimpleNet.* CVPR 2023; arXiv:2303.15140.
- Batzner, K. et al. (2024). *EfficientAD.* WACV 2024; arXiv:2303.14535.
- Lyu, S. et al. (2025). *MVREC / MVTec-FS.* AAAI 2025; arXiv:2412.16897.
- Li, J. et al. (2024). *PromptAD.* CVPR 2024; arXiv:2404.05231.
- Jeong, J. et al. (2023). *WinCLIP.* CVPR 2023.

**Foundations.**
- Rombach, R. et al. (2022). *High-Resolution Image Synthesis with Latent Diffusion Models.* CVPR 2022.
- Ho, J., Jain, A., & Abbeel, P. (2020). *Denoising Diffusion Probabilistic Models.* NeurIPS 2020.
- Hu, E. J. et al. (2022). *LoRA: Low-Rank Adaptation of Large Language Models.* ICLR 2022.
- Radford, A. et al. (2021). *CLIP.* ICML 2021.
- He, K. et al. (2016). *Deep Residual Learning.* CVPR 2016.
- Parmar, G. et al. (2022). *On Aliased Resizing and Surprising Subtleties in GAN Evaluation* (clean-fid). CVPR 2022.

---

## 6. Closing notes on three corrections to the original brief

1. **"~1-hour SD 2.1 LoRA fine-tune on Colab T4" is incorrect.** A realistic figure for a ~60-image defect dataset trained for the 3000 steps needed for visibly stable generation is 2.5–3 h on T4 free tier; HuggingFace's own SD 1.5 LoRA tutorial reports 5 h on a 2080 Ti, and the T4 is roughly 3× slower in fp16 tensor TFLOPS. The schedule in §3 is built on the corrected estimate.
2. **fp16 on SD 2.1 is *known* to NaN without SDPA or xformers.** Stability AI's own README warns of this and prescribes `ATTN_PRECISION=fp16`. Any training script that does not configure SDPA explicitly will silently produce all-black validations on T4. The implementation plan hard-codes this in `setup_lora_unet`.
3. **The (c)-vs-(d) ablation is the project's load-bearing contribution, not a sidebar.** Diff-II, GeNIe, and DA-Fusion each implicitly assume the diffusion prior contributes; none of them ablates it against the same operator without the prior. This project's narrow scope (one MVTec category, one classifier, one dataset) is precisely what makes the ablation tractable in 3 days and citable in a paper. Phrase the contribution this way in the introduction.
