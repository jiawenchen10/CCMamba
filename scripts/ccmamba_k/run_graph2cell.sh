#!/usr/bin/env bash
# CCMamba-K on graph datasets lifted to a cell complex (graph -> cell, cycle lifting).
# model = cell/ccmamba_k (models/nn/cell/ccmamba_k.py :: CCMambaK)
# NOTE: configs/model/cell/ccmamba_k.yaml already embeds CellCycleLifting as its
# own default transform; we still pass transforms=exp_cell/g2c_cycle explicitly
# here so the script is self-documenting and consistent with the other scripts.
#
# Usage:
#   bash scripts/ccmamba_k/run_graph2cell.sh [--dry-run]
# Env overrides: see _common.sh (PROJECT_ROOT, PYTHON_BIN, CUDA_DEVICE,
# CUDA_DEVICES, MAX_PARALLEL, SEEDS, DEPTHS, HIDDEN, DATASETS, RESULTS_ROOT, ...)

source "$(dirname "${BASH_SOURCE[0]}")/_common.sh" "$@"
HIDDEN="${HIDDEN:-128}"

MODEL_CONFIG="cell/ccmamba_k"
TRANSFORM="exp_cell/g2c_cycle"
TRANSFORM_WITH_DEGREE_FEATURES="exp_cell/g2c_cycle_with_degree_features"
DEPTH_KEY="model.backbone.n_layers"
DATASETS="${DATASETS:-${GRAPH_DATASETS}}"
RESULTS_ROOT="${RESULTS_ROOT:-${RESULTS_BASE}/ccmamba_k_graph2cell}"

mkdir -p "${RESULTS_ROOT}/logs"
MANIFEST="${RESULTS_ROOT}/manifest.tsv"
printf "dataset\tmodel\tdepth\tseed\tgpu\tstatus\tlog\n" > "${MANIFEST}"

run_one() {
  local dataset="$1" depth="$2" seed="$3" gpu_id="$4"
  local dataset_name log_file transform_config
  dataset_name="$(safe_name "${dataset}")"
  log_file="${RESULTS_ROOT}/logs/${dataset_name}_depth${depth}_seed${seed}.log"
  transform_config="${TRANSFORM}"
  case "${dataset}" in
    graph/IMDB-BINARY|graph/IMDB-MULTI)
      transform_config="${TRANSFORM_WITH_DEGREE_FEATURES}"
      ;;
  esac

  local cmd=(
    "${PYTHON_BIN}" -m topobench
    "model=${MODEL_CONFIG}"
    "dataset=${dataset}"
    "transforms=${transform_config}"
    "seed=${seed}"
    "dataset.split_params.data_seed=${seed}"
    "dataset.dataloader_params.batch_size=${BATCH_SIZE}"
    "model.feature_encoder.out_channels=${HIDDEN}"
    "model.feature_encoder.proj_dropout=0.3"
    "${DEPTH_KEY}=${depth}"
    "optimizer.parameters.lr=${LR}"
    "trainer.max_epochs=${MAX_EPOCHS}"
    "trainer.min_epochs=${MIN_EPOCHS}"
    "trainer.check_val_every_n_epoch=${CHECK_VAL_EVERY}"
    "callbacks.early_stopping.patience=${PATIENCE}"
    "logger=csv"
    "hydra.run.dir=${RESULTS_ROOT}/${dataset_name}/depth_${depth}/seed_${seed}"
    "hydra.sweep.dir=${RESULTS_ROOT}/${dataset_name}/depth_${depth}/multiruns"
  )

  echo "RUN dataset=${dataset} depth=${depth} seed=${seed} gpu=${gpu_id} transforms=${transform_config}"
  if [[ "${DRY_RUN}" -eq 1 ]]; then
    printf 'CUDA_VISIBLE_DEVICES=%q ' "${gpu_id}"; printf '%q ' "${cmd[@]}"; printf '\n'
    printf "%s\t%s\t%s\t%s\t%s\tdry-run\t%s\n" "${dataset}" "${MODEL_CONFIG}" "${depth}" "${seed}" "${gpu_id}" "${log_file}" >> "${MANIFEST}"
    return 0
  fi

  local status
  if CUDA_VISIBLE_DEVICES="${gpu_id}" "${cmd[@]}" > "${log_file}" 2>&1; then status="complete"; else status="failed"; fi
  printf "%s\t%s\t%s\t%s\t%s\t%s\t%s\n" "${dataset}" "${MODEL_CONFIG}" "${depth}" "${seed}" "${gpu_id}" "${status}" "${log_file}" >> "${MANIFEST}"
}

echo "PROJECT_ROOT=${PROJECT_ROOT}"
echo "MODEL=${MODEL_CONFIG} TRANSFORM=${TRANSFORM}"
echo "DATASETS=${DATASETS}"
echo "DEPTHS=${DEPTHS} SEEDS=${SEEDS}"
echo "CUDA_DEVICES=${CUDA_DEVICES} MAX_PARALLEL=${MAX_PARALLEL}"

job_index=0
for dataset in ${DATASETS}; do
  for depth in ${DEPTHS}; do
    for seed in ${SEEDS}; do
      gpu_id="$(gpu_for_job "${job_index}")"
      job_index=$((job_index + 1))
      if [[ "${DRY_RUN}" -eq 1 || "${MAX_PARALLEL}" -eq 1 ]]; then
        run_one "${dataset}" "${depth}" "${seed}" "${gpu_id}"
      else
        wait_for_slot
        run_one "${dataset}" "${depth}" "${seed}" "${gpu_id}" &
      fi
    done
  done
done

wait
echo "Finished. Manifest: ${MANIFEST}"
