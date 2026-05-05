# Defect SLERP

CPU-feasible latent interpolation for few-shot industrial defect augmentation on MVTec AD bottle.

The submission-ready path is the Pipeline-C CPU fallback:

- `E0`: 5-shot real images only.
- `E2`: 5-shot real images plus VAE-only SLERP synthetic defects.

The diffusion-conditioned `E3`/LoRA implementation remains available as optional GPU future work,
but it is not used for load-bearing CPU submission claims.

## Quick Start

Use Python 3.10 or 3.11; `pyproject.toml` intentionally excludes 3.12 for dependency
compatibility.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
make test
```

For a full CPU-only paper submission:

```bash
make cpu-submission
```

This cleans CPU-managed artifacts, runs `E0` and `E2` across MVP seeds `{42, 123, 2024}`,
generates balanced VAE-only SLERP samples per defect class, applies leakage-safe filtering,
computes quality metrics, and writes the paper/report/bundle/verify artifacts. The submission
config is `configs/cpu_submission.yaml`.

## Planned Workflow

```bash
make data           # validate/download MVTec AD bottle and write few-shot splits
make cpu-submission # full CPU E0/E2 fallback paper run using configs/cpu_submission.yaml
make generate       # one seed/mode latent SLERP generation from CONFIG
make filter         # CLIP + leakage-safe per-seed filter route
make quality        # FID/KID/CLIP RQ3 metrics for one seed/mode
make tier0          # condition-specific classify/evaluate matrix from experiment.conditions
make paper       # Tier-0 sections, tables, and manifest under paths.paper_root (includes quality metrics when present)
make report      # outputs/report/index.md + summary.json (artifact pointers)
make stats       # outputs/results.csv + outputs/stats.json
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
make lock        # outputs/lock/run_lock.json (re-verify tail matches digest; requires digest by default)
make emit        # outputs/emit/run_emit.json (CI-ready summary after lock; requires status=locked by default)
make ack         # outputs/ack/run_ack.json (acknowledge successful emit; requires ci_ready=true by default)
make certify     # outputs/certify/run_certify.json (certify governance ack; requires status=acknowledged + ci_ready by default)
make register    # outputs/register/run_register.json + append outputs/register/certified_runs.jsonl (requires certify by default)
make pin         # outputs/pin/run_pin.json (SHA-256 of register manifest + certified_runs.jsonl; requires register by default)
make attest      # outputs/attest/run_attest.json (re-verify register files match pin; requires pin by default)
make relay       # outputs/relay/run_relay.json (CI summary after attest; register_ci_ready=true by default)
make vouch       # outputs/vouch/run_vouch.json (acknowledge relay; requires register_ci_ready by default)
make ratify      # outputs/ratify/run_ratify.json (certify register-tail vouch; requires register_ci_ready by default)
make enroll      # outputs/enroll/run_enroll.json + append outputs/enroll/ratified_tail_runs.jsonl (requires ratify by default)
make moor        # outputs/moor/run_moor.json (SHA-256 of enroll manifest + ratified_tail_runs.jsonl; requires enroll by default)
make dock        # outputs/dock/run_dock.json (re-verify enroll files match moor; requires moor by default)
make buoy        # outputs/buoy/run_buoy.json (CI summary after dock; enroll_tail_ci_ready=true by default)
make cleat       # outputs/cleat/run_cleat.json (stamp after buoy; mirrors vouch after relay)
make belay       # outputs/belay/run_belay.json (after cleat; mirrors ratify after vouch)
make warp        # outputs/warp/run_warp.json + belayed_tail_runs.jsonl (after belay; mirrors enroll after ratify)
make haul        # outputs/haul/run_haul.json (SHA-256 of warp manifest + belayed_tail_runs.jsonl; mirrors moor after enroll)
make reeve       # outputs/reeve/run_reeve.json (re-verify warp files match haul; mirrors dock after moor)
make pipeline    # run data→…→reeve in order, including quality after filter (see pipeline.skip / pipeline.dry_run)
```

The enroll-side governance tail intentionally terminates at `reeve`. The first tail uses `buoy`
as the CI-ready summary after `dock`; the enroll-tail extension already starts from that buoy via
`cleat`/`belay`, appends the belayed catalog at `warp`, fingerprints it at `haul`, and performs the
terminal re-verification at `reeve`. Downstream CI should read `outputs/reeve/run_reeve.json` as the
final enroll-tail gate rather than expecting a second buoy-like summary.

Use `make test-data` for major data-gated checks. It runs `make data` first, then validates the actual MVTec AD bottle files, generated split JSONs, leakage checks, and preprocessing on real images. This target may download the full MVTec AD archive if `data/bottle` is not already present. Generated split files are written to `data/splits/bottle/` so the read-only raw dataset tree is not modified.

Optional GPU extension: `make lora` is wired as a one-step dry run by default
(`diffusion.dry_run: true`). It trains only on K-shot defect images from the split JSON, so it
does not touch held-out defect images. Install GPU extras before using the diffusion path:

```bash
pip install -r requirements-gpu.txt
# Optional: only if your chosen base_model is gated or needs a token
# huggingface-cli login
make lora
```

Set `diffusion.dry_run: false` (or override it in a local config) for the full category LoRA
training used by `E3`. `make generate` also requires diffusion extras; in `interpolation.mode:
diffusion` it expects a LoRA checkpoint, while `interpolation.mode: vae_only` scores the `E2`
path without loading LoRA weights. `make quality` uses `clean-fid` for FID/KID and
`transformers` CLIP for prompt similarity to `"a defective bottle"`.

## Methodological Guard Rails

- The synthetic filter must never train on held-out test defect images.
- Statistical reporting uses seed-mean paired differences, sign consistency, Cohen's d, and descriptive Wilcoxon p-values.
- CPU submission requires `E0` and `E2` across seeds `{42, 123, 2024}`.
- Diffusion-prior claims require a separate GPU run and are outside the CPU acceptance gate.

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
