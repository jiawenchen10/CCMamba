#!/usr/bin/env bash
# ============================================================================
# Table 2 ablation: route/neighborhood contribution inside lifted CC Mamba.
#
# This isolates which multi-rank relations are useful after the graph has been
# lifted to a combinatorial complex. The model, data, lifting, hidden size, and
# training budget are fixed; only model.backbone.neighborhoods changes.
#
# Default route set in configs/model/combinatorial/topossm.yaml:
#   [up_adjacency-1, up_incidence-0, down_incidence-2, 2-up_adjacency-0]
#
# Example:
#   bash scripts/paper_experiments/ablation/14_table2_route_neighborhood_ablation.sh
#   DATASETS="cocitation_cora" MAX_EPOCHS=5 bash scripts/paper_experiments/ablation/14_table2_route_neighborhood_ablation.sh
# ============================================================================
set -u

CUDA_DEVICE="${CUDA_DEVICE:-0}"
RESULTS_DIR="${RESULTS_DIR:-scripts/logs/table2_route_neighborhood_ablation}"
LOG_FILE="${LOG_FILE:-${RESULTS_DIR}/runs.log}"
FAILED_LOG_FILE="${FAILED_LOG_FILE:-${RESULTS_DIR}/failed_runs.log}"
WANDB_PROJECT="${WANDB_PROJECT:-TopoBench_A3_Table2}"

DATASETS="${DATASETS:-cocitation_cora cocitation_citeseer cocitation_pubmed}"
SEEDS="${SEEDS:-0,3,5,7,9}"
HIDDEN="${HIDDEN:-128}"
LAYERS="${LAYERS:-2}"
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
  "model=combinatorial/topossm"
  "transforms=exp_combinatorial/g2cc_graph_triangle_induced_cc"
  "optimizer.parameters.lr=0.005"
  "model.feature_encoder.out_channels=${HIDDEN}"
  "model.backbone.layers=${LAYERS}"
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

VARIANT_NAMES=(
  "full_routes"
  "adjacent_incidence_only"
  "upward_only"
  "remove_rank0_to_rank2_skip"
  "remove_rank2_to_rank1_down"
  "rank2_to_rank1_only"
  "rank0_to_rank2_skip_only"
  "rank1_to_rank2_only"
)

VARIANT_ROUTES=(
  "[up_adjacency-1,up_incidence-0,down_incidence-2,2-up_adjacency-0]"
  "[up_incidence-0,down_incidence-2]"
  "[up_incidence-0,up_adjacency-1,2-up_adjacency-0]"
  "[up_adjacency-1,up_incidence-0,down_incidence-2]"
  "[up_adjacency-1,up_incidence-0,2-up_adjacency-0]"
  "[down_incidence-2]"
  "[2-up_adjacency-0]"
  "[up_adjacency-1]"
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

echo "Table 2 route/neighborhood ablation" | tee -a "${LOG_FILE}"
echo "DATASETS=${DATASETS}" | tee -a "${LOG_FILE}"
echo "HIDDEN=${HIDDEN}, LAYERS=${LAYERS}, SEEDS=${SEEDS}" | tee -a "${LOG_FILE}"

for ds in ${DATASETS}; do
  dataset="graph/${ds}"
  for idx in "${!VARIANT_NAMES[@]}"; do
    name="${VARIANT_NAMES[$idx]}"
    routes="${VARIANT_ROUTES[$idx]}"

    run_topobench "[${name}] ${dataset} routes=${routes}" \
      python -m topobench \
        dataset="${dataset}" \
        "model.backbone.neighborhoods=${routes}" \
        "tags=[table2_route_ablation,${name}]" \
        "${COMMON_OVERRIDES[@]}"
  done
done

echo "Finished Table 2 ablation. Logs: ${LOG_FILE}"
echo "Failed commands, if any: ${FAILED_LOG_FILE}"
