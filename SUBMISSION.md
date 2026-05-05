# Submission Notes

## Scope

This is a CPU-only student project.

The submitted experiment is the Pipeline-C CPU fallback:

1. `E0`: 5-shot real images only.
2. `E2`: 5-shot real images plus VAE-only SLERP synthetic defects.

GPU-based LoRA, Stable Diffusion, and diffusion-conditioned generation are optional future work and
are not required for marking.

## Current Result

The current reproduced result is mixed. `E2` improves over `E0` numerically, but the improvement
does not meet the configured 5 percentage point threshold. The project should therefore be assessed
as an implemented experimental pipeline with inconclusive support, not as evidence that the
augmentation method reliably improves performance.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e ".[cpu]"
```

## Validation

```bash
ruff check src tests
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH=src pytest -q -m "not real_data"
PYTHONPATH=src python -m defectslerp.orchestration.cli smoke --config configs/cpu_submission.yaml
```

## Full CPU Run

```bash
make cpu-submission
```

To include the real-data integration tests at the end of the same script:

```bash
DEFECTSLERP_REQUIRE_REAL_DATA=1 make cpu-submission
```

## Final Artifact Checks

```bash
test -f outputs/eval/conditions/E0/summary.json
test -f outputs/eval/conditions/E2/summary.json
test -f outputs/stats.json
test -f outputs/results.csv
test -f outputs/report/index.md
test -f paper/tables/main_metrics.md
test -f paper/tables/paired_stats.md
test -f paper/tables/quality_metrics.md
python -m defectslerp.orchestration.cli verify --config configs/cpu_submission.yaml
python -m pip check
```

## Not Required

The following are not required for the submitted CPU pipeline:

1. CUDA
2. GPU
3. LoRA training
4. Stable Diffusion generation
5. `E3` diffusion-conditioned generation
