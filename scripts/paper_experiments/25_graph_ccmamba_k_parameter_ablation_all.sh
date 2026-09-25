#!/usr/bin/env bash
# ============================================================================
# Run all CCMamba-K graph-level parameter ablations with the same default
# training protocol as the CCMamba-S graph-level over-smoothing experiments.
#
# Includes:
#   1) graph/gmamba_k d_state sweep
#   2) graph/gmamba_k kernel_dim sweep
#   3) graph -> cell/ccmamba_k max_cell_length sweep
#
# Usage:
#   cd /public/chenjiawen/HG/TopoBench
#   CUDA_DEVICES="0 1 2 3" MAX_PARALLEL=4 \
#     bash scripts/paper_experiments/25_graph_ccmamba_k_parameter_ablation_all.sh
#
# Dry run:
#   bash scripts/paper_experiments/25_graph_ccmamba_k_parameter_ablation_all.sh --dry-run
# ============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export DATASETS="${DATASETS:-graph/MUTAG graph/PROTEINS graph/IMDB-BINARY graph/IMDB-MULTI graph/NCI1 graph/NCI109}"
export DEPTHS="${DEPTHS:-2}"
export SEEDS="${SEEDS:-0 3 5 7 9}"
export HIDDEN="${HIDDEN:-128}"
export BATCH_SIZE="${BATCH_SIZE:-1}"
export LR="${LR:-0.0005}"
export MAX_EPOCHS="${MAX_EPOCHS:-500}"
export MIN_EPOCHS="${MIN_EPOCHS:-50}"
export CHECK_VAL_EVERY="${CHECK_VAL_EVERY:-5}"
export PATIENCE="${PATIENCE:-10}"

echo "Running CCMamba-K d_state ablation"
bash "${SCRIPT_DIR}/22_graph_ccmamba_k_state_dim_ablation.sh" "$@"

echo "Running CCMamba-K kernel_dim ablation"
bash "${SCRIPT_DIR}/23_graph_ccmamba_k_kernel_dim_ablation.sh" "$@"

echo "Running CCMamba-K max_cell_length ablation"
bash "${SCRIPT_DIR}/24_graph2cell_ccmamba_k_max_cell_length_ablation.sh" "$@"

echo "Finished all CCMamba-K parameter ablations."
