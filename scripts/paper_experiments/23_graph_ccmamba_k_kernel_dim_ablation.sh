#!/usr/bin/env bash
# ============================================================================
# CCMamba-K graph-domain kernel dimension ablation.
#
# This script follows the CCMamba-S graph-level over-smoothing setup and keeps
# the structure fixed to the native graph domain while varying the kernel
# structural branch dimension kernel_dim in graph/gmamba_k.
#
# Usage:
#   cd /public/chenjiawen/HG/TopoBench
#   CUDA_DEVICES="0 1 2 3" MAX_PARALLEL=4 \
#     bash scripts/paper_experiments/23_graph_ccmamba_k_kernel_dim_ablation.sh
#
# Dry run:
#   bash scripts/paper_experiments/23_graph_ccmamba_k_kernel_dim_ablation.sh --dry-run
# ============================================================================

set -u
set -o pipefail

PROJECT_ROOT="${PROJECT_ROOT:-/public/chenjiawen/HG/TopoBench}"
PYTHON_BIN="${PYTHON_BIN:-/home/chenjiawen/miniconda3/envs/eqmb/bin/python}"
CUDA_DEVICE="${CUDA_DEVICE:-0}"
CUDA_DEVICES="${CUDA_DEVICES:-${CUDA_DEVICE}}"
MAX_PARALLEL="${MAX_PARALLEL:-1}"

MODEL_CONFIG="${MODEL_CONFIG:-graph/gmamba_k}"
TRANSFORM="${TRANSFORM:-auto}"
DATASETS="${DATASETS:-graph/MUTAG graph/PROTEINS graph/IMDB-BINARY graph/IMDB-MULTI graph/NCI1 graph/NCI109}"
KERNEL_DIMS="${KERNEL_DIMS:-8 16 32 64 128 256}"
DEPTHS="${DEPTHS:-2}"
SEEDS="${SEEDS:-0 3 5 7 9}"

HIDDEN="${HIDDEN:-128}"
BATCH_SIZE="${BATCH_SIZE:-1}"
LR="${LR:-0.0005}"
MAX_EPOCHS="${MAX_EPOCHS:-500}"
MIN_EPOCHS="${MIN_EPOCHS:-50}"
CHECK_VAL_EVERY="${CHECK_VAL_EVERY:-5}"
PATIENCE="${PATIENCE:-10}"
RESULTS_ROOT="${RESULTS_ROOT:-${PROJECT_ROOT}/results/23_graph_ccmamba_k_kernel_dim_ablation}"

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
printf "ablation\tkernel_dim\tdataset\tmodel_config\ttransform\tdepth\tseed\tgpu\tstatus\tlog\n" > "${MANIFEST}"

cd "${PROJECT_ROOT}" || exit 1

run_one() {
  local kernel_dim="$1" dataset="$2" depth="$3" seed="$4" gpu_id="$5"
  local dataset_name kernel_name results_model_name log_file

  dataset_name="$(safe_name "${dataset}")"
  kernel_name="kernel_${kernel_dim}"
  results_model_name="CCMamba_K_graph_${kernel_name}_D${depth}"
  log_file="${RESULTS_ROOT}/logs/${kernel_name}_${dataset_name}_depth${depth}_seed${seed}.log"

  local cmd=(
    "${PYTHON_BIN}" -m topobench
    "model=${MODEL_CONFIG}"
    "dataset=${dataset}"
    "seed=${seed}"
    "dataset.split_params.data_seed=${seed}"
    "dataset.dataloader_params.batch_size=${BATCH_SIZE}"
    "model.feature_encoder.out_channels=${HIDDEN}"
    "model.feature_encoder.proj_dropout=0.3"
    "model.backbone.num_layers=${depth}"
    "model.backbone.kernel_dim=${kernel_dim}"
    "optimizer.parameters.lr=${LR}"
    "++model.results_model_name=${results_model_name}"
    "trainer.max_epochs=${MAX_EPOCHS}"
    "trainer.min_epochs=${MIN_EPOCHS}"
    "trainer.check_val_every_n_epoch=${CHECK_VAL_EVERY}"
    "callbacks.early_stopping.patience=${PATIENCE}"
    "logger=csv"
    "hydra.run.dir=${RESULTS_ROOT}/${kernel_name}/${dataset_name}/depth_${depth}/seed_${seed}"
    "hydra.sweep.dir=${RESULTS_ROOT}/${kernel_name}/${dataset_name}/depth_${depth}/multiruns"
  )

  if [[ "${TRANSFORM}" != "auto" ]]; then
    cmd+=("transforms=${TRANSFORM}")
  fi
  if [[ "${FAST_DEV_RUN}" -eq 1 ]]; then
    cmd+=("+trainer.fast_dev_run=true")
  fi
  if [[ "${#HYDRA_OVERRIDES[@]}" -gt 0 ]]; then
    cmd+=("${HYDRA_OVERRIDES[@]}")
  fi

  echo "RUN ablation=kernel_dim kernel_dim=${kernel_dim} dataset=${dataset} depth=${depth} seed=${seed} gpu=${gpu_id}"
  if [[ "${DRY_RUN}" -eq 1 ]]; then
    printf 'CUDA_VISIBLE_DEVICES=%q ' "${gpu_id}"
    printf '%q ' "${cmd[@]}"
    printf '\n'
    printf "kernel_dim\t%s\t%s\t%s\t%s\t%s\t%s\t%s\tdry-run\t%s\n" \
      "${kernel_dim}" "${dataset}" "${MODEL_CONFIG}" "${TRANSFORM}" "${depth}" "${seed}" "${gpu_id}" "${log_file}" >> "${MANIFEST}"
    return 0
  fi

  local status
  if CUDA_VISIBLE_DEVICES="${gpu_id}" "${cmd[@]}" > "${log_file}" 2>&1; then
    status=complete
  else
    status=failed
  fi
  printf "kernel_dim\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n" \
    "${kernel_dim}" "${dataset}" "${MODEL_CONFIG}" "${TRANSFORM}" "${depth}" "${seed}" "${gpu_id}" "${status}" "${log_file}" >> "${MANIFEST}"
}

echo "PROJECT_ROOT=${PROJECT_ROOT}"
echo "RESULTS_ROOT=${RESULTS_ROOT}"
echo "MODEL=${MODEL_CONFIG} TRANSFORM=${TRANSFORM}"
echo "DATASETS=${DATASETS}"
echo "KERNEL_DIMS=${KERNEL_DIMS}"
echo "DEPTHS=${DEPTHS} SEEDS=${SEEDS}"
echo "HIDDEN=${HIDDEN} LR=${LR} BATCH_SIZE=${BATCH_SIZE}"
echo "CUDA_DEVICES=${CUDA_DEVICES_NORMALIZED} MAX_PARALLEL=${MAX_PARALLEL}"

job_index=0
for kernel_dim in ${KERNEL_DIMS}; do
  for dataset in ${DATASETS}; do
    for depth in ${DEPTHS}; do
      for seed in ${SEEDS}; do
        gpu_id="$(gpu_for_job "${job_index}")"
        job_index=$((job_index + 1))
        if [[ "${DRY_RUN}" -eq 1 || "${MAX_PARALLEL}" -eq 1 ]]; then
          run_one "${kernel_dim}" "${dataset}" "${depth}" "${seed}" "${gpu_id}"
        else
          wait_for_slot
          run_one "${kernel_dim}" "${dataset}" "${depth}" "${seed}" "${gpu_id}" &
        fi
      done
    done
  done
done

wait
echo "Finished. Manifest: ${MANIFEST}"
