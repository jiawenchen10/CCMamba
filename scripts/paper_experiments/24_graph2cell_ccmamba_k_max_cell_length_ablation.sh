#!/usr/bin/env bash
# ============================================================================
# CCMamba-K graph-to-cell maximum cell length ablation.
#
# This script follows the CCMamba-S graph-level over-smoothing setup, keeps the
# source data fixed to graph datasets, lifts them to cell complexes with
# CellCycleLifting, and varies the lifting parameter
# transforms.graph2cell_lifting.max_cell_length.
#
# Usage:
#   cd /public/chenjiawen/HG/TopoBench
#   CUDA_DEVICES="0 1 2 3" MAX_PARALLEL=4 \
#     bash scripts/paper_experiments/24_graph2cell_ccmamba_k_max_cell_length_ablation.sh
#
# Dry run:
#   bash scripts/paper_experiments/24_graph2cell_ccmamba_k_max_cell_length_ablation.sh --dry-run
# ============================================================================

set -u
set -o pipefail

PROJECT_ROOT="${PROJECT_ROOT:-/public/chenjiawen/HG/TopoBench}"
PYTHON_BIN="${PYTHON_BIN:-/home/chenjiawen/miniconda3/envs/eqmb/bin/python}"
CUDA_DEVICE="${CUDA_DEVICE:-0}"
CUDA_DEVICES="${CUDA_DEVICES:-${CUDA_DEVICE}}"
MAX_PARALLEL="${MAX_PARALLEL:-1}"

MODEL_CONFIG="${MODEL_CONFIG:-cell/ccmamba_k}"
TRANSFORM="${TRANSFORM:-exp_cell/g2c_cycle}"
DATASETS="${DATASETS:-graph/MUTAG graph/PROTEINS graph/IMDB-BINARY graph/IMDB-MULTI graph/NCI1 graph/NCI109}"
MAX_CELL_LENGTHS="${MAX_CELL_LENGTHS:-5 10 15 20 25 30}"
DEPTHS="${DEPTHS:-2}"
SEEDS="${SEEDS:-0 3 5 7 9}"

HIDDEN="${HIDDEN:-128}"
BATCH_SIZE="${BATCH_SIZE:-1}"
LR="${LR:-0.0005}"
MAX_EPOCHS="${MAX_EPOCHS:-500}"
MIN_EPOCHS="${MIN_EPOCHS:-50}"
CHECK_VAL_EVERY="${CHECK_VAL_EVERY:-5}"
PATIENCE="${PATIENCE:-10}"
RESULTS_ROOT="${RESULTS_ROOT:-${PROJECT_ROOT}/results/24_graph2cell_ccmamba_k_max_cell_length_ablation}"

export WANDB_MODE="${WANDB_MODE:-disabled}"
export PROJECT_ROOT
export PYTHONPATH="${PROJECT_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

CUDA_DEVICES_NORMALIZED="${CUDA_DEVICES//,/ }"
read -r -a GPU_IDS <<< "${CUDA_DEVICES_NORMALIZED}"
if [[ "${#GPU_IDS[@]}" -eq 0 ]]; then
  echo "CUDA_DEVICES is empty; set CUDA_DEVICES='0 1 2 3' or CUDA_DEVICE=0" >&2
  exit 2
fi

if ! [[ "${MAX_PARALLEL}" =~ ^[0-9]+$ ]] || [[ "${MAX_PARALLEL}" -lt 1 ]]; then
  echo "MAX_PARALLEL must be a positive integer, got: ${MAX_PARALLEL}" >&2
  exit 2
fi

safe_name() {
  echo "$1" | tr '/:' '__'
}

gpu_for_job() {
  local job_index="$1"
  echo "${GPU_IDS[$((job_index % ${#GPU_IDS[@]}))]}"
}

wait_for_slot() {
  local running
  while true; do
    running="$(jobs -pr | wc -l)"
    if [[ "${running}" -lt "${MAX_PARALLEL}" ]]; then
      break
    fi
    wait -n
  done
}

DRY_RUN=0
FAST_DEV_RUN=0
HYDRA_OVERRIDES=()
for arg in "$@"; do
  case "${arg}" in
    --dry-run) DRY_RUN=1 ;;
    --fast-dev-run) FAST_DEV_RUN=1 ;;
    *) HYDRA_OVERRIDES+=("${arg}") ;;
  esac
done

mkdir -p "${RESULTS_ROOT}/logs"
MANIFEST="${RESULTS_ROOT}/manifest.tsv"
printf "ablation\tmax_cell_length\tdataset\tmodel_config\ttransform\tdepth\tseed\tgpu\tstatus\tlog\n" > "${MANIFEST}"

cd "${PROJECT_ROOT}" || exit 1

run_one() {
  local max_cell_length="$1" dataset="$2" depth="$3" seed="$4" gpu_id="$5"
  local dataset_name cell_length_name results_model_name log_file

  dataset_name="$(safe_name "${dataset}")"
  cell_length_name="max_cell_length_${max_cell_length}"
  results_model_name="CCMamba_K_graph2cell_${cell_length_name}_D${depth}"
  log_file="${RESULTS_ROOT}/logs/${cell_length_name}_${dataset_name}_depth${depth}_seed${seed}.log"

  local cmd=(
    "${PYTHON_BIN}" -m topobench
    "model=${MODEL_CONFIG}"
    "dataset=${dataset}"
    "transforms=${TRANSFORM}"
    "seed=${seed}"
    "dataset.split_params.data_seed=${seed}"
    "dataset.dataloader_params.batch_size=${BATCH_SIZE}"
    "model.feature_encoder.out_channels=${HIDDEN}"
    "model.feature_encoder.proj_dropout=0.3"
    "model.backbone.n_layers=${depth}"
    "transforms.graph2cell_lifting.max_cell_length=${max_cell_length}"
    "optimizer.parameters.lr=${LR}"
    "++model.results_model_name=${results_model_name}"
    "trainer.max_epochs=${MAX_EPOCHS}"
    "trainer.min_epochs=${MIN_EPOCHS}"
    "trainer.check_val_every_n_epoch=${CHECK_VAL_EVERY}"
    "callbacks.early_stopping.patience=${PATIENCE}"
    "logger=csv"
    "hydra.run.dir=${RESULTS_ROOT}/${cell_length_name}/${dataset_name}/depth_${depth}/seed_${seed}"
    "hydra.sweep.dir=${RESULTS_ROOT}/${cell_length_name}/${dataset_name}/depth_${depth}/multiruns"
  )

  if [[ "${FAST_DEV_RUN}" -eq 1 ]]; then
    cmd+=("+trainer.fast_dev_run=true")
  fi
  if [[ "${#HYDRA_OVERRIDES[@]}" -gt 0 ]]; then
    cmd+=("${HYDRA_OVERRIDES[@]}")
  fi

  echo "RUN ablation=max_cell_length max_cell_length=${max_cell_length} dataset=${dataset} depth=${depth} seed=${seed} gpu=${gpu_id}"
  if [[ "${DRY_RUN}" -eq 1 ]]; then
    printf 'CUDA_VISIBLE_DEVICES=%q ' "${gpu_id}"
    printf '%q ' "${cmd[@]}"
    printf '\n'
    printf "max_cell_length\t%s\t%s\t%s\t%s\t%s\t%s\t%s\tdry-run\t%s\n" \
      "${max_cell_length}" "${dataset}" "${MODEL_CONFIG}" "${TRANSFORM}" "${depth}" "${seed}" "${gpu_id}" "${log_file}" >> "${MANIFEST}"
    return 0
  fi

  local status
  if CUDA_VISIBLE_DEVICES="${gpu_id}" "${cmd[@]}" > "${log_file}" 2>&1; then
    status=complete
  else
    status=failed
  fi
  printf "max_cell_length\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n" \
    "${max_cell_length}" "${dataset}" "${MODEL_CONFIG}" "${TRANSFORM}" "${depth}" "${seed}" "${gpu_id}" "${status}" "${log_file}" >> "${MANIFEST}"
}

echo "PROJECT_ROOT=${PROJECT_ROOT}"
echo "RESULTS_ROOT=${RESULTS_ROOT}"
echo "MODEL=${MODEL_CONFIG} TRANSFORM=${TRANSFORM}"
echo "DATASETS=${DATASETS}"
echo "MAX_CELL_LENGTHS=${MAX_CELL_LENGTHS}"
echo "DEPTHS=${DEPTHS} SEEDS=${SEEDS}"
echo "HIDDEN=${HIDDEN} LR=${LR} BATCH_SIZE=${BATCH_SIZE}"
echo "CUDA_DEVICES=${CUDA_DEVICES_NORMALIZED} MAX_PARALLEL=${MAX_PARALLEL}"

job_index=0
for max_cell_length in ${MAX_CELL_LENGTHS}; do
  for dataset in ${DATASETS}; do
    for depth in ${DEPTHS}; do
      for seed in ${SEEDS}; do
        gpu_id="$(gpu_for_job "${job_index}")"
        job_index=$((job_index + 1))
        if [[ "${DRY_RUN}" -eq 1 || "${MAX_PARALLEL}" -eq 1 ]]; then
          run_one "${max_cell_length}" "${dataset}" "${depth}" "${seed}" "${gpu_id}"
        else
          wait_for_slot
          run_one "${max_cell_length}" "${dataset}" "${depth}" "${seed}" "${gpu_id}" &
        fi
      done
    done
  done
done

wait
echo "Finished. Manifest: ${MANIFEST}"
