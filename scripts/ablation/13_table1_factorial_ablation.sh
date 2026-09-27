#!/usr/bin/env bash
# ============================================================================
# Table 1 ablation: disentangle CC abstraction, SSM encoder, and lifting.
#
# Factorial design on the same dataset/splits/training budget:
#   A = GNN    + raw graph
#   B = GNN    + lifted combinatorial complex
#   C = Mamba  + raw graph
#   D = Mamba  + lifted combinatorial complex (CCMamba/TopoSSM)
#
# Report:
#   CC abstraction gain  = B - A
#   SSM-on-CC gain       = D - B
#   CC benefit for SSM   = D - C
#   interaction          = D - C - (B - A)
#
# Example:
#   bash scripts/paper_experiments/ablation/13_table1_factorial_ablation.sh
#   DATASETS="cocitation_cora" MAX_EPOCHS=5 bash scripts/paper_experiments/ablation/13_table1_factorial_ablation.sh
# ============================================================================
set -u

CUDA_DEVICE="${CUDA_DEVICE:-0}"
RESULTS_DIR="${RESULTS_DIR:-scripts/logs/table1_factorial_ablation}"
LOG_FILE="${LOG_FILE:-${RESULTS_DIR}/runs.log}"
FAILED_LOG_FILE="${FAILED_LOG_FILE:-${RESULTS_DIR}/failed_runs.log}"
WANDB_PROJECT="${WANDB_PROJECT:-TopoBench_A3_Table1}"

DATASETS="${DATASETS:-cocitation_cora cocitation_citeseer cocitation_pubmed}"
SEEDS="${SEEDS:-0,3,5,7,9}"
HIDDEN="${HIDDEN:-128}"
LAYERS="${LAYERS:-2}"
ROUTE_GNN_LAYERS="${ROUTE_GNN_LAYERS:-1}"
MAX_EPOCHS="${MAX_EPOCHS:-500}"
MIN_EPOCHS="${MIN_EPOCHS:-50}"
CHECK_VAL_EVERY="${CHECK_VAL_EVERY:-5}"
PATIENCE="${PATIENCE:-10}"
BATCH_SIZE="${BATCH_SIZE:-1}"

export WANDB_MODE="${WANDB_MODE:-disabled}"

mkdir -p "${RESULTS_DIR}"
> "${LOG_FILE}"
> "${FAILED_LOG_FILE}"

COMMON_OVERRIDES=(
  "optimizer.parameters.lr=0.005"
  "model.feature_encoder.out_channels=${HIDDEN}"
  "dataset.split_params.data_seed=${SEEDS}"
  "dataset.dataloader_params.batch_size=${BATCH_SIZE}"
  "trainer.max_epochs=${MAX_EPOCHS}"
  "trainer.min_epochs=${MIN_EPOCHS}"
  "trainer.check_val_every_n_epoch=${CHECK_VAL_EVERY}"
  "callbacks.early_stopping.patience=${PATIENCE}"
  "logger.wandb.project=${WANDB_PROJECT}"
  "train=true"
  "test=true"
  "--multirun"
)

run_topobench() {
  local label="$1"
  shift

  echo "[$(date '+%F %T')] ${label}" | tee -a "${LOG_FILE}"
  echo "CUDA_VISIBLE_DEVICES=${CUDA_DEVICE} $*" | tee -a "${LOG_FILE}"

  CUDA_VISIBLE_DEVICES="${CUDA_DEVICE}" "$@" 2>&1 | tee -a "${LOG_FILE}"
  local status=${PIPESTATUS[0]}
  if [ "${status}" -ne 0 ]; then
    echo "FAILED (${status}): ${label}" | tee -a "${FAILED_LOG_FILE}"
  fi
  return "${status}"
}

echo "Table 1 factorial ablation" | tee -a "${LOG_FILE}"
echo "DATASETS=${DATASETS}" | tee -a "${LOG_FILE}"
echo "HIDDEN=${HIDDEN}, LAYERS=${LAYERS}, SEEDS=${SEEDS}" | tee -a "${LOG_FILE}"

for ds in ${DATASETS}; do
  dataset="graph/${ds}"

  run_topobench "[A] GNN + raw graph | ${dataset}" \
    python -m topobench \
      model=graph/gcn \
      dataset="${dataset}" \
      transforms=liftings/no_lifting \
      model.backbone.num_layers="${LAYERS}" \
      "${COMMON_OVERRIDES[@]}"

  run_topobench "[B] GNN + lifted CC | ${dataset}" \
    python -m topobench \
      model=combinatorial/topotune \
      dataset="${dataset}" \
      transforms=exp_combinatorial/g2cc_graph_triangle_induced_cc \
      model.tune_gnn=models.GCN \
      model.backbone.layers="${LAYERS}" \
      model.backbone.GNN.num_layers="${ROUTE_GNN_LAYERS}" \
      "${COMMON_OVERRIDES[@]}"

  run_topobench "[C] Mamba + raw graph | ${dataset}" \
    python -m topobench \
      model=graph/gmamba \
      dataset="${dataset}" \
      transforms=liftings/no_lifting \
      model.backbone.num_layers="${LAYERS}" \
      "${COMMON_OVERRIDES[@]}"

  run_topobench "[D] Mamba + lifted CC | ${dataset}" \
    python -m topobench \
      model=combinatorial/topossm \
      dataset="${dataset}" \
      transforms=exp_combinatorial/g2cc_graph_triangle_induced_cc \
      model.backbone.layers="${LAYERS}" \
      "${COMMON_OVERRIDES[@]}"
done

echo "Finished Table 1 ablation. Logs: ${LOG_FILE}"
echo "Failed commands, if any: ${FAILED_LOG_FILE}"
