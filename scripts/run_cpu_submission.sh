#!/usr/bin/env bash
set -euo pipefail

CONFIG="${CONFIG:-configs/cpu_submission.yaml}"
SEEDS="${SEEDS:-42 123 2024}"

echo "Using CPU submission config: ${CONFIG}"
echo "0/6 clean CPU-managed artifacts"
rm -rf \
  outputs/classify/conditions/E0 \
  outputs/classify/conditions/E2 \
  outputs/eval/conditions/E0 \
  outputs/eval/conditions/E2 \
  outputs/generate \
  outputs/filter \
  outputs/quality \
  outputs/report \
  outputs/bundle \
  outputs/verify \
  outputs/complete
rm -f outputs/eval/summary.json outputs/results.csv outputs/stats.json
find paper/generated -type f -delete 2>/dev/null || true
find paper/tables -type f -delete 2>/dev/null || true
find paper/sections -type f ! -name ".gitkeep" -delete 2>/dev/null || true
find paper/figs -type f ! -name ".gitkeep" -delete 2>/dev/null || true

echo "1/6 data"
make data CONFIG="${CONFIG}"

echo "2/6 VAE-only generation, filtering, and quality"
for seed in ${SEEDS}; do
  tmp_config="outputs/runs/cpu_submission_seed_${seed}_vae_only.yaml"
  mkdir -p "$(dirname "${tmp_config}")"
  python - "${CONFIG}" "${tmp_config}" "${seed}" <<'PY'
import sys
from pathlib import Path

import yaml

src, dst, seed = sys.argv[1], sys.argv[2], int(sys.argv[3])
cfg = yaml.safe_load(Path(src).read_text(encoding="utf-8"))
cfg["seed"] = seed
cfg.setdefault("diffusion", {})["seed"] = seed
cfg.setdefault("interpolation", {})["mode"] = "vae_only"
cfg.setdefault("generate", {})["lora_checkpoint"] = None
cfg.setdefault("quality", {})["seed"] = seed
cfg["quality"]["mode"] = "vae_only"
Path(dst).write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
PY
  make generate CONFIG="${tmp_config}"
  make filter CONFIG="${tmp_config}"
  make quality CONFIG="${tmp_config}"
done

echo "3/6 E0/E2 Tier-0 classifier/evaluation matrix"
make tier0 CONFIG="${CONFIG}"

echo "4/6 stats, figures, paper, report"
make stats CONFIG="${CONFIG}"
make figures CONFIG="${CONFIG}"
make paper CONFIG="${CONFIG}"
make report CONFIG="${CONFIG}"

echo "5/6 bundle verification"
make bundle CONFIG="${CONFIG}"
make verify CONFIG="${CONFIG}"
make complete CONFIG="${CONFIG}"
make report CONFIG="${CONFIG}"
make bundle CONFIG="${CONFIG}"
make verify CONFIG="${CONFIG}"
make complete CONFIG="${CONFIG}"

echo "6/6 final checks"
ruff check src tests
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH=src pytest -q
make test-data CONFIG="${CONFIG}"

echo "CPU-only submission artifacts are under outputs/eval/conditions, outputs/stats.json, paper/, and outputs/report/."
