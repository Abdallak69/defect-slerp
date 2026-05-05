# Limitations

This Tier-0 study is intentionally scoped to the MVTec AD bottle category, three MVP seeds, and
ResNet-18 evaluation. FID/KID are reported with a real-real floor because the generated sample
sets are small; negative or mixed results are interpreted through paired seed differences rather
than isolated best-seed scores.

Diffusion-conditioned augmentation is not evaluated in this CPU-only submission. That extension requires GPU hardware or a separate long-running compute environment.
