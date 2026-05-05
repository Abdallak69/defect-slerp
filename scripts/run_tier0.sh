#!/usr/bin/env bash
set -euo pipefail

CONFIG="${CONFIG:-configs/base.yaml}"

echo "Using config: ${CONFIG}"
echo "1/7 data"
make data CONFIG="${CONFIG}"

echo "2/7 LoRA checkpoint for diffusion path"
make lora CONFIG="${CONFIG}"

echo "3/7 synthetic generation and filtering for E2/E3"
for seed in 42 123 2024; do
  for mode in vae_only diffusion; do
    tmp_config="outputs/runs/tier0_seed_${seed}_${mode}.yaml"
    mkdir -p "$(dirname "${tmp_config}")"
    python - "${CONFIG}" "${tmp_config}" "${seed}" "${mode}" <<'PY'
import sys
from pathlib import Path

import yaml

src, dst, seed, mode = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
cfg = yaml.safe_load(Path(src).read_text(encoding="utf-8"))
cfg.setdefault("seed", seed)
cfg["seed"] = seed
cfg.setdefault("diffusion", {})["seed"] = seed
cfg.setdefault("interpolation", {})["mode"] = mode
if mode == "vae_only":
    cfg.setdefault("generate", {})["lora_checkpoint"] = None
Path(dst).write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
PY
    make generate CONFIG="${tmp_config}"
    make filter CONFIG="${tmp_config}"
  done
done

echo "4/7 generation quality"
for seed in 42 123 2024; do
  for mode in vae_only diffusion; do
    tmp_config="outputs/runs/tier0_quality_seed_${seed}_${mode}.yaml"
    python - "${CONFIG}" "${tmp_config}" "${seed}" "${mode}" <<'PY'
import sys
from pathlib import Path

import yaml

src, dst, seed, mode = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
cfg = yaml.safe_load(Path(src).read_text(encoding="utf-8"))
cfg["seed"] = seed
cfg.setdefault("diffusion", {})["seed"] = seed
cfg.setdefault("quality", {})["seed"] = seed
cfg["quality"]["mode"] = mode
Path(dst).write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
PY
    make quality CONFIG="${tmp_config}"
  done
done

echo "5/7 Tier-0 classifier/evaluation matrix"
make tier0 CONFIG="${CONFIG}"

echo "6/7 stats, figures, paper, report"
make stats CONFIG="${CONFIG}"
make figures CONFIG="${CONFIG}"
make paper CONFIG="${CONFIG}"
make report CONFIG="${CONFIG}"

echo "7/7 release verification chain"
make bundle CONFIG="${CONFIG}"
make verify CONFIG="${CONFIG}"

echo "Tier-0 artifacts are under outputs/eval/conditions, outputs/stats.json, paper/, and outputs/report/."
