# Experiments

Target experimental conditions include ``E0``–``E4`` (see repository README).
This CPU-only submission evaluates the fallback comparison ``E2`` vs ``E0`` across the MVP seeds. The success rule is the configured paired macro-F1 threshold, so a numerical increase is not treated as support unless it clears that threshold.

_Seed protocol:_ MVP seeds `42, 123, 2024` unless overridden in configuration.
