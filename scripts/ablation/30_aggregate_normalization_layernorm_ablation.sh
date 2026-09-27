#!/usr/bin/env bash
set -u
set -o pipefail

# E2. Unnormalized vs normalized aggregate ablation for Proposition 5.
# Runs:
#   aggregate_mode in {unnormalized, normalized, remove_z}
#   use_layernorm in {true, false}
# on real TopoBench datasets and, if configured, synthetic cardinality datasets.


CUDA_DEVICES="${CUDA_DEVICES:-0}"
MAX_PARALLEL="${MAX_PARALLEL:-1}"

MODELS="${MODELS:-graph/gmamba_k combinatorial/ccmamba_k}"
REAL_DATASETS="${REAL_DATASETS:-graph/MUTAG graph/PROTEINS graph/roman_empire graph/cocitation_cora graph/cocitation_citeseer}"
SYNTHETIC_DATASETS="${SYNTHETIC_DATASETS:-}"
AGGREGATE_MODES="${AGGREGATE_MODES:-unnormalized normalized remove_z}"
LAYERNORM_STATES="${LAYERNORM_STATES:-true false}"
DEPTHS="${DEPTHS:-2}"
SEEDS="${SEEDS:-0 3 5 7 9}"

HIDDEN="${HIDDEN:-128}"
BATCH_SIZE="${BATCH_SIZE:-1}"
LR="${LR:-0.0005}"
MAX_EPOCHS="${MAX_EPOCHS:-300}"
MIN_EPOCHS="${MIN_EPOCHS:-30}"
CHECK_VAL_EVERY="${CHECK_VAL_EVERY:-5}"
PATIENCE="${PATIENCE:-10}"
RESULTS_ROOT="${RESULTS_ROOT:-${PROJECT_ROOT}/results/30_aggregate_normalization_layernorm_ablation}"
EXTRA_ARGS="${EXTRA_ARGS:-}"
REQUIRE_SYNTHETIC="${REQUIRE_SYNTHETIC:-0}"

export WANDB_MODE="${WANDB_MODE:-disabled}"

CUDA_DEVICES_NORMALIZED="${CUDA_DEVICES//,/ }"
read -r -a GPU_IDS <<< "${CUDA_DEVICES_NORMALIZED}"
if [[ "${#GPU_IDS[@]}" -eq 0 ]]; then
  echo "CUDA_DEVICES is empty; set CUDA_DEVICES='0 1 2 3'." >&2
  exit 2
fi

mkdir -p "${RESULTS_ROOT}/logs"
MANIFEST="${RESULTS_ROOT}/manifest.tsv"
printf "experiment\tmodel\tdataset\taggregate_mode\tuse_layernorm\tdepth\tseed\tgpu\tstatus\tlog\n" > "${MANIFEST}"

cd "${PROJECT_ROOT}" || exit 1

safe_name() {
  echo "$1" | tr '/:' '__'
}

gpu_for_job() {
  local job_index="$1"
  echo "${GPU_IDS[$((job_index % ${#GPU_IDS[@]}))]}"
}

depth_key_for_model() {
  case "$1" in
    graph/*) echo "model.backbone.num_layers" ;;
    combinatorial/*) echo "model.backbone.layers" ;;
    hypergraph/*|simplicial/*|cell/*) echo "model.backbone.n_layers" ;;
    *) echo "model.backbone.n_layers" ;;
  esac
}

dataset_config_exists() {
  local dataset="$1"
  [[ -f "${PROJECT_ROOT}/configs/dataset/${dataset}.yaml" ]]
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

run_one() {
  local model="$1" dataset="$2" aggregate_mode="$3" use_layernorm="$4" depth="$5" seed="$6" gpu_id="$7"
  local model_name dataset_name agg_name ln_name depth_key log_file status
  model_name="$(safe_name "${model}")"
  dataset_name="$(safe_name "${dataset}")"
  agg_name="$(safe_name "${aggregate_mode}")"
  ln_name="layernorm_${use_layernorm}"
  depth_key="$(depth_key_for_model "${model}")"
  log_file="${RESULTS_ROOT}/logs/${model_name}_${dataset_name}_${agg_name}_${ln_name}_depth${depth}_seed${seed}.log"

  local cmd=(
    "${PYTHON_BIN}" -m topobench
    "model=${model}"
    "dataset=${dataset}"
    "seed=${seed}"
    "dataset.split_params.data_seed=${seed}"
    "${depth_key}=${depth}"
    "model.feature_encoder.out_channels=${HIDDEN}"
    "model.backbone.aggregate_mode=${aggregate_mode}"
    "model.backbone.use_layernorm=${use_layernorm}"
    "optimizer.parameters.lr=${LR}"
    "dataset.dataloader_params.batch_size=${BATCH_SIZE}"
    "trainer.max_epochs=${MAX_EPOCHS}"
    "trainer.min_epochs=${MIN_EPOCHS}"
    "trainer.check_val_every_n_epoch=${CHECK_VAL_EVERY}"
    "callbacks.early_stopping.patience=${PATIENCE}"
    "logger=csv"
    "++model.results_model_name=E2_${model_name}_${agg_name}_${ln_name}_D${depth}"
    "hydra.run.dir=${RESULTS_ROOT}/hydra/${model_name}/${dataset_name}/${agg_name}/${ln_name}/depth_${depth}/seed_${seed}"
    "hydra.sweep.dir=${RESULTS_ROOT}/hydra/${model_name}/${dataset_name}/${agg_name}/${ln_name}/depth_${depth}/multiruns"
  )
  if [[ -n "${EXTRA_ARGS}" ]]; then
    # shellcheck disable=SC2206
    cmd+=( ${EXTRA_ARGS} )
  fi

  echo "RUN E2 model=${model} dataset=${dataset} aggregate=${aggregate_mode} layernorm=${use_layernorm} depth=${depth} seed=${seed} gpu=${gpu_id}"
  if CUDA_VISIBLE_DEVICES="${gpu_id}" "${cmd[@]}" > "${log_file}" 2>&1; then
    status=success
  else
    status=failed
  fi
  printf "E2\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n" \
    "${model}" "${dataset}" "${aggregate_mode}" "${use_layernorm}" "${depth}" "${seed}" "${gpu_id}" "${status}" "${log_file}" >> "${MANIFEST}"
}

DATASETS="${REAL_DATASETS}"
if [[ -n "${SYNTHETIC_DATASETS}" ]]; then
  DATASETS="${DATASETS} ${SYNTHETIC_DATASETS}"
elif [[ "${REQUIRE_SYNTHETIC}" == "1" ]]; then
  echo "REQUIRE_SYNTHETIC=1 but SYNTHETIC_DATASETS is empty. Add cardinality dataset configs first." >&2
  exit 3
fi

echo "PROJECT_ROOT=${PROJECT_ROOT}"
echo "RESULTS_ROOT=${RESULTS_ROOT}"
echo "MODELS=${MODELS}"
echo "DATASETS=${DATASETS}"
echo "AGGREGATE_MODES=${AGGREGATE_MODES}"
echo "LAYERNORM_STATES=${LAYERNORM_STATES}"

job_index=0
for dataset in ${DATASETS}; do
  if ! dataset_config_exists "${dataset}"; then
    echo "SKIP missing dataset config: ${dataset}" >&2
    continue
  fi
  for model in ${MODELS}; do
    for aggregate_mode in ${AGGREGATE_MODES}; do
      for use_layernorm in ${LAYERNORM_STATES}; do
        for depth in ${DEPTHS}; do
          for seed in ${SEEDS}; do
            gpu_id="$(gpu_for_job "${job_index}")"
            job_index=$((job_index + 1))
            if [[ "${MAX_PARALLEL}" -eq 1 ]]; then
              run_one "${model}" "${dataset}" "${aggregate_mode}" "${use_layernorm}" "${depth}" "${seed}" "${gpu_id}"
            else
              wait_for_slot
              run_one "${model}" "${dataset}" "${aggregate_mode}" "${use_layernorm}" "${depth}" "${seed}" "${gpu_id}" &
            fi
          done
        done
      done
    done
  done
done

wait
echo "Finished E2. Manifest: ${MANIFEST}"
