#!/usr/bin/env bash
set -euo pipefail

# Train the four models used in the permutation-equivariance table, then run
# the rank-wise equivariance and prediction-gap test.
#
# Typical use on the server:
#   CUDA_VISIBLE_DEVICES=0 MAX_EPOCHS=300 bash scripts/paper_experiments/30b_train_and_test_equivariance.sh
#
# Fast smoke test:
#   CUDA_VISIBLE_DEVICES=0 MAX_EPOCHS=1 SAMPLES=2 PERMUTATIONS=3 bash scripts/paper_experiments/30b_train_and_test_equivariance.sh

PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$(dirname "$0")/../.." && pwd)}"
cd "${PROJECT_ROOT}"
export PROJECT_ROOT
export HYDRA_FULL_ERROR=1
export WANDB_MODE="${WANDB_MODE:-disabled}"

CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export CUDA_VISIBLE_DEVICES

GPU_INDEX="${GPU_INDEX:-0}"
DEVICE="${DEVICE:-cuda:0}"
MAX_EPOCHS="${MAX_EPOCHS:-300}"
PATIENCE="${PATIENCE:-50}"
SEED="${SEED:-42}"
DATA_SEED="${DATA_SEED:-0}"
SAMPLES="${SAMPLES:-32}"
PERMUTATIONS="${PERMUTATIONS:-100}"
DATASETS="${DATASETS:-graph/MUTAG graph/PROTEINS graph/IMDB-BINARY graph/IMDB-MULTI}"

RESULTS_ROOT="${RESULTS_ROOT:-${PROJECT_ROOT}/results/30b_permutation_equivariance_train_test}"
TRAIN_ROOT="${RESULTS_ROOT}/train"
TABLE_ROOT="${RESULTS_ROOT}/equivariance_table"
LOG_ROOT="${RESULTS_ROOT}/logs"
mkdir -p "${TRAIN_ROOT}" "${TABLE_ROOT}" "${LOG_ROOT}"

PYTHON_BIN="${PYTHON_BIN:-python}"

find_best_ckpt() {
  local run_dir="$1"
  local ckpt_dir="${run_dir}/checkpoints"
  if [[ ! -d "${ckpt_dir}" ]]; then
    echo "No checkpoint directory found: ${ckpt_dir}" >&2
    return 1
  fi
  local ckpt
  ckpt="$(find "${ckpt_dir}" -maxdepth 1 -type f -name '*.ckpt' | sort | tail -n 1)"
  if [[ -z "${ckpt}" ]]; then
    echo "No .ckpt found under: ${ckpt_dir}" >&2
    return 1
  fi
  echo "${ckpt}"
}

run_train() {
  local name="$1"
  shift
  local run_dir="${TRAIN_ROOT}/${name}"
  local log_file="${LOG_ROOT}/${name}.log"
  rm -rf "${run_dir}"
  mkdir -p "${run_dir}"

  echo "[$(date '+%F %T')] Training ${name}" >&2
  echo "  output: ${run_dir}" >&2

  "${PYTHON_BIN}" -m topobench \
    logger=csv \
    seed="${SEED}" \
    dataset.split_params.data_seed="${DATA_SEED}" \
    trainer.devices="[${GPU_INDEX}]" \
    trainer.max_epochs="${MAX_EPOCHS}" \
    callbacks.early_stopping.patience="${PATIENCE}" \
    hydra.run.dir="${run_dir}" \
    "$@" 2>&1 | tee "${log_file}" >&2

  find_best_ckpt "${run_dir}"
}

sanitize_dataset() {
  echo "$1" | tr '/-' '__'
}

for DATASET in ${DATASETS}; do
  DATASET_TAG="$(sanitize_dataset "${DATASET}")"
  echo "[$(date '+%F %T')] ===== Dataset ${DATASET} ====="

  # 1) GAT on the original graph domain.
  GAT_CKPT="$(run_train \
    "${DATASET_TAG}_gat" \
    dataset="${DATASET}" \
    model=graph/gat_no_edge_attr)"
  export GAT_CKPT

  # 2) CCMamba-S forward-only on graph-to-cell complexes.
  CCMAMBA_S_FORWARD_CKPT="$(run_train \
    "${DATASET_TAG}_ccmamba_s_forward" \
    dataset="${DATASET}" \
    model=cell/ccmamba_ablation \
    transforms=exp_cell/g2c_cycle \
    model.backbone.variant=forward_only)"
  export CCMAMBA_S_FORWARD_CKPT

  # 3) CCMamba-S BiMamba/full scan on graph-to-cell complexes.
  CCMAMBA_S_BIMAMBA_CKPT="$(run_train \
    "${DATASET_TAG}_ccmamba_s_bimamba" \
    dataset="${DATASET}" \
    model=cell/ccmamba_ablation \
    transforms=exp_cell/g2c_cycle \
    model.backbone.variant=full)"
  export CCMAMBA_S_BIMAMBA_CKPT

  # 4) CCMamba-K on graph-to-cell complexes.
  CCMAMBA_K_CKPT="$(run_train \
    "${DATASET_TAG}_ccmamba_k" \
    dataset="${DATASET}" \
    model=cell/ccmamba_k \
    transforms=exp_cell/g2c_cycle)"
  export CCMAMBA_K_CKPT

  DATASET_RESULT_ROOT="${RESULTS_ROOT}/${DATASET_TAG}"
  DATASET_TABLE_ROOT="${TABLE_ROOT}/${DATASET_TAG}"
  mkdir -p "${DATASET_RESULT_ROOT}" "${DATASET_TABLE_ROOT}"

  cat > "${DATASET_RESULT_ROOT}/checkpoints.env" <<EOF
export GAT_CKPT="${GAT_CKPT}"
export CCMAMBA_S_FORWARD_CKPT="${CCMAMBA_S_FORWARD_CKPT}"
export CCMAMBA_S_BIMAMBA_CKPT="${CCMAMBA_S_BIMAMBA_CKPT}"
export CCMAMBA_K_CKPT="${CCMAMBA_K_CKPT}"
EOF

  echo "[$(date '+%F %T')] Checkpoints for ${DATASET}"
  cat "${DATASET_RESULT_ROOT}/checkpoints.env"

  echo "[$(date '+%F %T')] Running permutation-equivariance test for ${DATASET}"
  "${PYTHON_BIN}" scripts/paper_experiments/30b_permutation_equivariance_table.py \
    --dataset "${DATASET}" \
    --output-dir "${DATASET_TABLE_ROOT}" \
    --samples "${SAMPLES}" \
    --permutations "${PERMUTATIONS}" \
    --seed "${SEED}" \
    --device "${DEVICE}" 2>&1 | tee "${LOG_ROOT}/${DATASET_TAG}_equivariance_table.log"
done

echo "[$(date '+%F %T')] Done"
echo "Results:"
echo "  ${TABLE_ROOT}/<dataset>/permutation_equivariance_table.tex"
echo "  ${TABLE_ROOT}/<dataset>/permutation_equivariance_table.csv"
echo "  ${TABLE_ROOT}/<dataset>/permutation_equivariance_summary.json"
