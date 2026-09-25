#!/usr/bin/env bash
set -euo pipefail

# BREC graph expressiveness experiment for CCMamba-K(graph) and integrated graph backbones.
#
# Examples:
#   bash scripts/paper_experiments/26_brec_graph_expressiveness.sh --download
#   MODELS="ccmamba-k gin kp-gnn graphormer" SEEDS="2023 2024" \
#     bash scripts/paper_experiments/26_brec_graph_expressiveness.sh --download
#   PAIR_START=0 PAIR_END=2 EPOCHS=1 \
#     bash scripts/paper_experiments/26_brec_graph_expressiveness.sh --download

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${PROJECT_ROOT}"

MODELS="${MODELS:-ccmamba-k gin base ngnn ds-gnn dss-gnn sun ppgn gnn-ak de-ngnn kp-gnn kc-setgnn i2gnn gsn graphormer osan sparsewl swl dropgnn non-gnn}"
SEEDS="${SEEDS:-2023}"
BREC_ROOT="${BREC_ROOT:-${PROJECT_ROOT}/data/BREC}"
OUTPUT_DIR="${OUTPUT_DIR:-${PROJECT_ROOT}/results/26_brec_graph_expressiveness}"
DEVICE="${DEVICE:-cuda:0}"
EPOCHS="${EPOCHS:-20}"
PAIR_START="${PAIR_START:-0}"
PAIR_END="${PAIR_END:-400}"

for model in ${MODELS}; do
  for seed in ${SEEDS}; do
    echo "Running BREC expressiveness: model=${model} seed=${seed}"
    python scripts/paper_experiments/26_brec_graph_expressiveness.py \
      --model "${model}" \
      --seed "${seed}" \
      --device "${DEVICE}" \
      --epochs "${EPOCHS}" \
      --pair-start "${PAIR_START}" \
      --pair-end "${PAIR_END}" \
      --brec-root "${BREC_ROOT}" \
      --output-dir "${OUTPUT_DIR}" \
      "$@"
  done
done
