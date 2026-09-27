#!/usr/bin/env bash
# Component ablation for CCMamba-S (cellular) on graph classification datasets.
# This script uses copied ablation-only model/config files and does not modify
# the main cell/ccmamba implementation.

set -u
set -o pipefail


CUDA_DEVICE="${CUDA_DEVICE:-0}"
CUDA_DEVICES="${CUDA_DEVICES:-${CUDA_DEVICE}}"
MAX_PARALLEL="${MAX_PARALLEL:-1}"
SEEDS="${SEEDS:-0 3 5 7 9}"
DEPTHS="${DEPTHS:-2}"
HIDDEN="${HIDDEN:-32}"
BATCH_SIZE="${BATCH_SIZE:-1}"
LR="${LR:-0.001}"
MAX_EPOCHS="${MAX_EPOCHS:-500}"
MIN_EPOCHS="${MIN_EPOCHS:-50}"
CHECK_VAL_EVERY="${CHECK_VAL_EVERY:-5}"
PATIENCE="${PATIENCE:-10}"
RESULTS_ROOT="${RESULTS_ROOT:-${PROJECT_ROOT}/results/cell_ccmamba_component_ablation}"

DATASETS="${DATASETS:-graph/MUTAG graph/PROTEINS graph/IMDB-BINARY graph/IMDB-MULTI graph/NCI1 graph/NCI109}"
VARIANTS="${VARIANTS:-full no_bimamba forward_only no_selection no_inter_rank no_residual_ffn}"

export WANDB_MODE="${WANDB_MODE:-disabled}"
export PROJECT_ROOT

read -r -a GPU_IDS <<< "${CUDA_DEVICES}"
if [[ "${#GPU_IDS[@]}" -eq 0 ]]; then
  echo "CUDA_DEVICES is empty; set CUDA_DEVICES='0 1 2 3' or CUDA_DEVICE=0" >&2
  exit 2
fi

safe_name() {
  echo "$1" | tr '/:' '__'
}

gpu_for_job() {
  local job_index="$1"
  echo "${GPU_IDS[$((job_index % ${#GPU_IDS[@]}))]}"
}

variant_label() {
  case "$1" in
    full) echo "Full" ;;
    no_bimamba) echo "w/o BiMamba" ;;
    forward_only) echo "forward-only" ;;
    no_selection) echo "w/o selection" ;;
    no_inter_rank) echo "w/o inter-rank" ;;
    no_residual_ffn) echo "w/o residual+FFN" ;;
    *) echo "$1" ;;
  esac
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
for arg in "$@"; do
  case "${arg}" in
    --dry-run) DRY_RUN=1 ;;
  esac
done

mkdir -p "${RESULTS_ROOT}/logs"
MANIFEST="${RESULTS_ROOT}/manifest.tsv"
printf "dataset\tvariant\tmodel_config\tdepth\tseed\tgpu\tstatus\tlog\n" > "${MANIFEST}"

cd "${PROJECT_ROOT}" || exit 1

run_one() {
  local dataset="$1" variant="$2" depth="$3" seed="$4" gpu_id="$5"
  local dataset_name variant_name variant_slug log_file disable_inter_rank readout_name
  dataset_name="$(safe_name "${dataset}")"
  variant_name="$(variant_label "${variant}")"
  variant_slug="$(safe_name "${variant}")"
  log_file="${RESULTS_ROOT}/logs/${dataset_name}_${variant_slug}_depth${depth}_seed${seed}.log"
  disable_inter_rank=false
  readout_name=PropagateSignalDown
  if [[ "${variant}" == "no_inter_rank" ]]; then
    disable_inter_rank=true
    readout_name=NoReadOut
  fi

  local cmd=(
    "${PYTHON_BIN}" -m topobench
    "model=cell/ccmamba_ablation"
    "dataset=${dataset}"
    "transforms=exp_cell/g2c_cycle"
    "seed=${seed}"
    "dataset.split_params.data_seed=${seed}"
    "dataset.dataloader_params.batch_size=${BATCH_SIZE}"
    "model.feature_encoder.out_channels=${HIDDEN}"
    "model.feature_encoder.proj_dropout=0.3"
    "model.backbone.n_layers=${depth}"
    "model.backbone.variant=${variant}"
    "model.backbone_wrapper.disable_inter_rank=${disable_inter_rank}"
    "model.readout.readout_name=${readout_name}"
    "++model.results_model_name=CCMamba-S-Cellular-${variant_slug}"
    "optimizer.parameters.lr=${LR}"
    "trainer.max_epochs=${MAX_EPOCHS}"
    "trainer.min_epochs=${MIN_EPOCHS}"
    "trainer.check_val_every_n_epoch=${CHECK_VAL_EVERY}"
    "callbacks.early_stopping.patience=${PATIENCE}"
    "logger=csv"
    "hydra.run.dir=${RESULTS_ROOT}/${dataset_name}/${variant_slug}/depth_${depth}/seed_${seed}"
    "hydra.sweep.dir=${RESULTS_ROOT}/${dataset_name}/${variant_slug}/depth_${depth}/multiruns"
  )

  echo "RUN dataset=${dataset} variant=${variant_name} depth=${depth} seed=${seed} gpu=${gpu_id}"
  if [[ "${DRY_RUN}" -eq 1 ]]; then
    printf 'CUDA_VISIBLE_DEVICES=%q ' "${gpu_id}"; printf '%q ' "${cmd[@]}"; printf '\n'
    printf "%s\t%s\t%s\t%s\t%s\t%s\tdry-run\t%s\n" \
      "${dataset}" "${variant_name}" "cell/ccmamba_ablation" "${depth}" "${seed}" "${gpu_id}" "${log_file}" >> "${MANIFEST}"
    return 0
  fi

  local status
  if CUDA_VISIBLE_DEVICES="${gpu_id}" "${cmd[@]}" > "${log_file}" 2>&1; then
    status=complete
  else
    status=failed
  fi
  printf "%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n" \
    "${dataset}" "${variant_name}" "cell/ccmamba_ablation" "${depth}" "${seed}" "${gpu_id}" "${status}" "${log_file}" >> "${MANIFEST}"
}

echo "PROJECT_ROOT=${PROJECT_ROOT}"
echo "RESULTS_ROOT=${RESULTS_ROOT}"
echo "CUDA_DEVICES=${CUDA_DEVICES} MAX_PARALLEL=${MAX_PARALLEL}"
echo "DATASETS=${DATASETS}"
echo "VARIANTS=${VARIANTS}"
echo "DEPTHS=${DEPTHS} SEEDS=${SEEDS}"

job_index=0
for dataset in ${DATASETS}; do
  for variant in ${VARIANTS}; do
    for depth in ${DEPTHS}; do
      for seed in ${SEEDS}; do
        gpu_id="$(gpu_for_job "${job_index}")"
        job_index=$((job_index + 1))
        if [[ "${DRY_RUN}" -eq 1 || "${MAX_PARALLEL}" -eq 1 ]]; then
          run_one "${dataset}" "${variant}" "${depth}" "${seed}" "${gpu_id}"
        else
          wait_for_slot
          run_one "${dataset}" "${variant}" "${depth}" "${seed}" "${gpu_id}" &
        fi
      done
    done
  done
done

wait
echo "Finished. Manifest: ${MANIFEST}"
