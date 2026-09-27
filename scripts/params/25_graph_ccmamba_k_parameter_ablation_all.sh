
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
