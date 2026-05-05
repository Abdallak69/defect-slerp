# Defect SLERP

CPU-feasible latent interpolation for few-shot industrial defect augmentation on MVTec AD bottle.

This repository is submitted as a CPU-only student project. The submitted experiment is the
Pipeline-C CPU fallback:

1. `E0`: 5-shot real images only.
2. `E2`: 5-shot real images plus VAE-only SLERP synthetic defects.

GPU-based LoRA, Stable Diffusion, and diffusion-conditioned `E3` generation are retained as
optional future work. They are not required to run, assess, or reproduce the submitted CPU result.

## Current Result

The current reproduced CPU result is mixed. `E2` improves over `E0` numerically, but the mean
macro-F1 improvement is about 3.8 percentage points, below the configured 5.0 percentage point
success threshold. The paired comparison is therefore marked unsupported.

This project should be read as an implemented experimental pipeline with honest inconclusive
support, not as evidence that the method reliably improves performance.

## Setup

Use Python 3.10 or 3.11; `pyproject.toml` intentionally excludes 3.12 for dependency compatibility.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e ".[cpu]"
```

`requirements.txt` is a convenience alias for the same CPU extra.

## Fast Validation

```bash
ruff check src tests
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH=src pytest -q -m "not real_data"
PYTHONPATH=src python -m defectslerp.orchestration.cli smoke --config configs/cpu_submission.yaml
```

## Full CPU Run

```bash
make cpu-submission
```

This command uses `configs/cpu_submission.yaml`, cleans CPU-managed outputs, regenerates VAE-only
SLERP synthetic samples for seeds `42`, `123`, and `2024`, filters them with the CPU route, trains
and evaluates `E0` and `E2`, then writes stats, figures, paper sections, report, bundle, verify, and
completion artifacts.

The full command runs lint and non-real-data tests at the end. To also run the real-data integration
tests as part of the same script, use:

```bash
DEFECTSLERP_REQUIRE_REAL_DATA=1 make cpu-submission
```

Expected handoff outputs include:

```text
outputs/eval/conditions/E0/summary.json
outputs/eval/conditions/E2/summary.json
outputs/results.csv
outputs/stats.json
outputs/report/index.md
outputs/bundle/bundle_manifest.json
outputs/verify/verify_report.json
outputs/complete/run_complete.json
paper/tables/main_metrics.md
paper/tables/paired_stats.md
paper/tables/quality_metrics.md
paper/sections/results.md
paper/sections/conclusion.md
```

## Optional Future Work Not Used In The Submitted CPU Pipeline

The repository contains optional support for GPU-based LoRA and diffusion-conditioned generation.
These components are not part of the submitted CPU experiment.

To explore them separately:

```bash
pip install -r requirements-gpu.txt
make lora
```

Diffusion-conditioned generation requires a suitable GPU environment, model access, and a LoRA
checkpoint. It is outside the CPU submission acceptance gate.

## Methodological Guard Rails

- The synthetic filter must not train on held-out test defect images.
- Statistical reporting uses seed-mean paired differences, sign consistency, Cohen's d, and
  descriptive Wilcoxon p-values.
- CPU submission verification requires `E0` and `E2` across seeds `42`, `123`, and `2024`.
- Diffusion-prior claims require a separate GPU run and are not made in this submission.

## Layout

```text
configs/                 YAML configs, including configs/cpu_submission.yaml
src/defectslerp/         Python package
tests/                   Unit and integration tests
paper/                   Generated paper sections, tables, and figures
notebooks/               Optional notes only; no notebook is required for submission
data/                    Runtime dataset location, gitignored
checkpoints/             Runtime checkpoints, gitignored
outputs/                 Runtime outputs, gitignored
```
