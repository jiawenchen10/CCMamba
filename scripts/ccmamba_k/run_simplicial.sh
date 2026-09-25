#!/usr/bin/env bash
# CCMamba-K on simplicial-domain data.
# MANTRA/Manifold40 use native simplicial topology; PM25CC uses its rank-0
# graph view lifted to a simplicial complex for the simplex comparison.
# model = simplicial/smamba_k (models/nn/simplicial/smamba_k.py :: SMambaK)
#
# Usage:
#   bash scripts/ccmamba_k/run_simplicial.sh [--dry-run]
# Env overrides: see _common.sh (PROJECT_ROOT, PYTHON_BIN, CUDA_DEVICE,
# CUDA_DEVICES, MAX_PARALLEL, SEEDS, DEPTHS, HIDDEN, DATASETS, RESULTS_ROOT, ...)

source "$(dirname "${BASH_SOURCE[0]}")/_common.sh" "$@"
HIDDEN="${HIDDEN:-128}"

MODEL_CONFIG="simplicial/smamba_k"
TRANSFORM="${TRANSFORM:-auto}"
DEPTH_KEY="model.backbone.n_layers"
DATASETS="${DATASETS:-${SIMPLICIAL_DATASETS}}"
RESULTS_ROOT="${RESULTS_ROOT:-${RESULTS_BASE}/ccmamba_k_simplicial}"

mkdir -p "${RESULTS_ROOT}/logs"
MANIFEST="${RESULTS_ROOT}/manifest.tsv"
printf "dataset\tmodel\tdepth\tseed\tgpu\tstatus\tlog\n" > "${MANIFEST}"

run_one() {
  local dataset="$1" depth="$2" seed="$3" gpu_id="$4"
  local dataset_name log_file
  local batch_size
  dataset_name="$(safe_name "${dataset}")"
  log_file="${RESULTS_ROOT}/logs/${dataset_name}_depth${depth}_seed${seed}.log"
  batch_size="$(dataset_batch_size "${dataset}")"

  local cmd=(
    "${PYTHON_BIN}" -m topobench
    "model=${MODEL_CONFIG}"
    "dataset=${dataset}"
    "seed=${seed}"
    "dataset.split_params.data_seed=${seed}"
    "dataset.dataloader_params.batch_size=${batch_size}"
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
  local transform="${TRANSFORM}"
  if [[ "${transform}" == "auto" ]]; then
    case "${dataset}" in
      graph/pm25cc)
        transform="liftings/graph2simplicial_default"
        ;;
      simplicial/manifold40)
        transform="dataset_defaults/manifold40"
        ;;
    esac
  fi
  if [[ "${transform}" != "auto" ]]; then
    cmd+=("transforms=${transform}")
  fi
  case "${dataset}" in
    simplicial/mantra_*)
      cmd+=("model.readout.readout_name=NoReadOut")
      ;;
  esac

  if [[ "${dataset}" == "graph/pm25cc" ]]; then
    cmd+=("model.readout.readout_name=PropagateSignalDown")
  fi

  echo "RUN dataset=${dataset} depth=${depth} seed=${seed} gpu=${gpu_id}"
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

if [[ "${DRY_RUN}" -ne 1 && " ${DATASETS} " == *" graph/pm25cc "* ]]; then
  echo "Checking native PM25CC dataset"
  if ! "${PYTHON_BIN}" scripts/analysis/check_pm25cc_dataset.py \
      > "${RESULTS_ROOT}/logs/dataset_check_pm25cc.log" 2>&1; then
    echo "PM25CC dataset check failed: ${RESULTS_ROOT}/logs/dataset_check_pm25cc.log" >&2
    exit 1
  fi
fi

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
