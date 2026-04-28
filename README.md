# Defect SLERP

Diffusion latent interpolation for few-shot industrial defect augmentation on MVTec AD bottle.

This repository is the implementation scaffold for the v1.0 project plan plus the v1.1 methodological addendum. The core experiment compares:

- `E0`: 5-shot real images only.
- `E1`: 5-shot real images plus classical augmentation.
- `E2`: 5-shot real images plus VAE-only SLERP synthetic defects.
- `E3`: 5-shot real images plus diffusion-conditioned SLERP synthetic defects.
- `E4`: classical augmentation plus diffusion-conditioned SLERP.

Tier 0 must preserve the load-bearing comparison: `E3` vs `E2`.

## Quick Start

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
make test
```

## Planned Workflow

```bash
make data
make lora
make generate   # latent SLERP → PNGs under outputs/generate/ (needs diffusion extras + LoRA checkpoint for E3)
make filter      # CLIP similarity gate → outputs/filter/<seed>/<mode>/ + filtered.jsonl (needs transformers from diffusion extras)
make classify    # ResNet-18 on MVTec split → outputs/classify/seed_<seed>/best.pt + metrics.json
make evaluate    # aggregate metrics.json across MVP seeds → outputs/eval/summary.json
make paper       # Tier-0 section stubs + tables + manifest under paths.paper_root (optional matplotlib for fig)
make report      # outputs/report/index.md + summary.json (artifact pointers)
make stats       # outputs/results.csv + outputs/stats.json (paired E3/E2-style tests need eval/conditions/*/summary.json)
make figures     # paper/figs/macro_f1_by_condition.png + figures_manifest.json (needs matplotlib from eval extras)
make bundle      # outputs/bundle/bundle_manifest.json (+ optional mirror under outputs/bundle/mirror/)
make verify      # outputs/verify/verify_report.json (set verify.strict for CI gate)
make archive     # outputs/archive/*.zip + archive_manifest.json (prefers bundle/mirror/ when populated)
make release     # outputs/release/release_manifest.json + archive.sha256 (checksum of archive zip)
make ledger      # append one JSON line to outputs/ledger/runs.jsonl (requires release when ledger.require_release)
make complete    # outputs/complete/run_complete.json (final artifact snapshot + verify/ledger summary)
make provenance  # outputs/provenance/run_provenance.json (Python/platform + pip freeze excerpt)
make export      # outputs/export/latest/… handoff copies + export_manifest.json
make seal        # outputs/seal/run_seal.json (SHA-256 per export file + bundle digest)
make gate        # outputs/gate/run_gate.json (handoff readiness; set gate.strict / gate.require_verify_pass for CI)
make receipt     # outputs/receipt/runs.jsonl (append seal digest + gate outcome; requires passing gate by default)
make publish     # outputs/publish/run_publish.json (canonical handoff path manifest; set publish.strict for CI)
make closeout    # outputs/closeout/run_closeout.json (terminal stamp + optional publish snapshot)
make snapshot    # outputs/snapshot/<ts>/… copies of closeout/publish/seal/gate/export manifest/receipt
make pack        # outputs/pack/snapshot_<bundle>.zip + run_pack.json (zip of latest snapshot folder)
make handoff     # outputs/handoff/latest/bundle.zip + run_pack.json + handoff_manifest.json (stable paths for CI)
make witness     # outputs/witness/run_witness.json (post-handoff record + optional bundle SHA-256 re-check)
make finish      # outputs/finish/run_finish.json (terminal stamp; requires witness bundle_sha256_verified by default)
make index       # outputs/index/run_index.json + append outputs/index/runs_index.jsonl (requires finish complete by default)
make digest      # outputs/digest/run_digest.json (SHA-256 of witness/finish/index manifests + runs_index.jsonl; requires index by default)
make pipeline    # run data→…→digest in order (see pipeline.skip / pipeline.dry_run in configs/base.yaml)
```

Use `make test-data` for major data-gated checks. It runs `make data` first, then validates the actual MVTec AD bottle files, generated split JSONs, leakage checks, and preprocessing on real images. This target may download the full MVTec AD archive if `data/bottle` is not already present. Generated split files are written to `data/splits/bottle/` so the read-only raw dataset tree is not modified.

`make lora` is wired as a one-step dry run by default (`diffusion.dry_run: true`). It trains only on the K-shot defect images from `data/splits/bottle/seed_42.json`, so it does not touch held-out defect images. Install the diffusion extras before running it:

```bash
pip install -r requirements.txt
# Optional: only if your chosen base_model is gated or needs a token
# huggingface-cli login
make lora
```

## Methodological Guard Rails

- The synthetic filter must never train on held-out test defect images.
- Statistical reporting uses seed-mean paired differences, sign consistency, Cohen's d, and descriptive Wilcoxon p-values.
- Tier 0 requires `E0`, `E2`, and `E3` across seeds `{42, 123, 2024}`.
- If Pipeline D fails entirely, the fallback paper becomes a Pipeline-C-only VAE SLERP baseline study.

## Layout

```text
configs/                 YAML configs and ablation grids
src/defectslerp/         Python package
tests/                   Starter unit tests
notebooks/               Colab notebook placeholders and workflow notes
paper/                   Paper skeleton and generated figures
data/                    Runtime dataset location, gitignored
checkpoints/             Runtime checkpoints, gitignored
outputs/                 Runtime outputs, gitignored
```
