# Results

## Aggregate classification (current pipeline run)

- **E0 macro-F1:** 0.4594 ± 0.0110 (n=3)
- **E2 macro-F1:** 0.4971 ± 0.1275 (n=3)

## Generation quality (current quality run)

- **Quality runs loaded:** 3
- **RQ3 supported by run:** [True, True, False]
- **FID(real, synthetic) mean:** 64.6922
- **KID(real, synthetic) mean:** 0.046909
- **CLIP mean:** 0.2512

See ``tables/main_metrics.md`` for the seed-level table.
See ``tables/quality_metrics.md`` for RQ3 quality metrics.

**Note:** CPU-only submission statistics use only ``E2`` vs ``E0``. Diffusion-conditioned comparisons are outside this submission.
