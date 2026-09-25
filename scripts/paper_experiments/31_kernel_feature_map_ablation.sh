#!/usr/bin/env bash
set -u
set -o pipefail

# E3. Kernel feature map psi ablation for Remark 5.
# Sweeps feature_map and d_psi (= model.backbone.kernel_dim).
# Supports TopoBench real/synthetic datasets and BREC/SR pairwise expressiveness.

PROJECT_ROOT="${PROJECT_ROOT:-/public/chenjiawen/HG/TopoBench}"
PYTHON_BIN="${PYTHON_BIN:-/home/chenjiawen/miniconda3/envs/eqmb/bin/python}"
CUDA_DEVICES="${CUDA_DEVICES:-0}"
MAX_PARALLEL="${MAX_PARALLEL:-1}"

RUN_TOPOBENCH="${RUN_TOPOBENCH:-1}"
RUN_BREC="${RUN_BREC:-1}"
RUN_SR25="${RUN_SR25:-1}"

MODELS="${MODELS:-graph/gmamba_k}"
DATASETS="${DATASETS:-graph/CSL}"
SYNTHETIC_DATASETS="${SYNTHETIC_DATASETS:-}"
FEATURE_MAPS="${FEATURE_MAPS:-rff_gaussian rff_laplacian porf elu_plus_one relu identity}"
KERNEL_DIMS="${KERNEL_DIMS:-8 16 32 64 128 256 512}"
DEPTHS="${DEPTHS:-2}"
SEEDS="${SEEDS:-0 3 5 7 9}"

HIDDEN="${HIDDEN:-128}"
BATCH_SIZE="${BATCH_SIZE:-1}"
LR="${LR:-0.0005}"
MAX_EPOCHS="${MAX_EPOCHS:-300}"
MIN_EPOCHS="${MIN_EPOCHS:-30}"
CHECK_VAL_EVERY="${CHECK_VAL_EVERY:-5}"
PATIENCE="${PATIENCE:-10}"

BREC_MODELS="${BREC_MODELS:-ccmamba-k}"
BREC_DEVICE="${BREC_DEVICE:-cuda:0}"
BREC_EPOCHS="${BREC_EPOCHS:-20}"
BREC_PAIR_START="${BREC_PAIR_START:-0}"
BREC_PAIR_END="${BREC_PAIR_END:-400}"
SR25_PAIR_START="${SR25_PAIR_START:-60}"
SR25_PAIR_END="${SR25_PAIR_END:-160}"

RESULTS_ROOT="${RESULTS_ROOT:-${PROJECT_ROOT}/results/31_kernel_feature_map_ablation}"
EXTRA_ARGS="${EXTRA_ARGS:-}"
BREC_EXTRA_ARGS="${BREC_EXTRA_ARGS:-}"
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
printf "experiment\tbenchmark\tmodel\tdataset\tfeature_map\tkernel_dim\tdepth\tseed\tgpu\tstatus\tlog\n" > "${MANIFEST}"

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

run_topobench_one() {
  local model="$1" dataset="$2" feature_map="$3" kernel_dim="$4" depth="$5" seed="$6" gpu_id="$7"
  local model_name dataset_name fmap_name depth_key log_file status
  model_name="$(safe_name "${model}")"
  dataset_name="$(safe_name "${dataset}")"
  fmap_name="$(safe_name "${feature_map}")"
  depth_key="$(depth_key_for_model "${model}")"
  log_file="${RESULTS_ROOT}/logs/topobench_${model_name}_${dataset_name}_${fmap_name}_k${kernel_dim}_depth${depth}_seed${seed}.log"

  local cmd=(
    "${PYTHON_BIN}" -m topobench
    "model=${model}"
    "dataset=${dataset}"
    "seed=${seed}"
    "dataset.split_params.data_seed=${seed}"
    "${depth_key}=${depth}"
    "model.feature_encoder.out_channels=${HIDDEN}"
    "model.backbone.feature_map=${feature_map}"
    "model.backbone.kernel_dim=${kernel_dim}"
    "model.backbone.aggregate_mode=unnormalized"
    "model.backbone.use_layernorm=true"
    "optimizer.parameters.lr=${LR}"
    "dataset.dataloader_params.batch_size=${BATCH_SIZE}"
    "trainer.max_epochs=${MAX_EPOCHS}"
    "trainer.min_epochs=${MIN_EPOCHS}"
    "trainer.check_val_every_n_epoch=${CHECK_VAL_EVERY}"
    "callbacks.early_stopping.patience=${PATIENCE}"
    "logger=csv"
    "++model.results_model_name=E3_${model_name}_${fmap_name}_k${kernel_dim}_D${depth}"
    "hydra.run.dir=${RESULTS_ROOT}/hydra/${model_name}/${dataset_name}/${fmap_name}/k_${kernel_dim}/depth_${depth}/seed_${seed}"
    "hydra.sweep.dir=${RESULTS_ROOT}/hydra/${model_name}/${dataset_name}/${fmap_name}/k_${kernel_dim}/depth_${depth}/multiruns"
  )
  if [[ -n "${EXTRA_ARGS}" ]]; then
    # shellcheck disable=SC2206
    cmd+=( ${EXTRA_ARGS} )
  fi

  echo "RUN E3 TopoBench model=${model} dataset=${dataset} feature_map=${feature_map} kernel_dim=${kernel_dim} depth=${depth} seed=${seed} gpu=${gpu_id}"
  if CUDA_VISIBLE_DEVICES="${gpu_id}" "${cmd[@]}" > "${log_file}" 2>&1; then
    status=success
  else
    status=failed
  fi
  printf "E3\ttopobench\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n" \
    "${model}" "${dataset}" "${feature_map}" "${kernel_dim}" "${depth}" "${seed}" "${gpu_id}" "${status}" "${log_file}" >> "${MANIFEST}"
}

run_brec_one() {
  local benchmark="$1" pair_start="$2" pair_end="$3" model="$4" feature_map="$5" kernel_dim="$6" seed="$7" gpu_id="$8"
  local fmap_name log_file status
  fmap_name="$(safe_name "${feature_map}")"
  log_file="${RESULTS_ROOT}/logs/${benchmark}_${model}_${fmap_name}_k${kernel_dim}_seed${seed}.log"
  echo "RUN E3 ${benchmark} model=${model} feature_map=${feature_map} kernel_dim=${kernel_dim} seed=${seed} gpu=${gpu_id}"
  if CUDA_VISIBLE_DEVICES="${gpu_id}" MODELS="${model}" SEEDS="${seed}" DEVICE="${BREC_DEVICE}" EPOCHS="${BREC_EPOCHS}" \
    PAIR_START="${pair_start}" PAIR_END="${pair_end}" OUTPUT_DIR="${RESULTS_ROOT}/${benchmark,,}/${model}/${fmap_name}/k_${kernel_dim}/seed_${seed}" \
    bash "${PROJECT_ROOT}/scripts/paper_experiments/26_brec_graph_expressiveness.sh" \
      --feature-map "${feature_map}" --kernel-dim "${kernel_dim}" ${BREC_EXTRA_ARGS} > "${log_file}" 2>&1; then
    status=success
  else
    status=failed
  fi
  printf "E3\t%s\t%s\t%s\t%s\t%s\t-\t%s\t%s\t%s\t%s\n" \
    "${benchmark}" "${model}" "${benchmark}_${pair_start}_${pair_end}" "${feature_map}" "${kernel_dim}" "${seed}" "${gpu_id}" "${status}" "${log_file}" >> "${MANIFEST}"
}

if [[ "${RUN_TOPOBENCH}" == "1" ]]; then
  ALL_DATASETS="${DATASETS}"
  if [[ -n "${SYNTHETIC_DATASETS}" ]]; then
    ALL_DATASETS="${ALL_DATASETS} ${SYNTHETIC_DATASETS}"
  elif [[ "${REQUIRE_SYNTHETIC}" == "1" ]]; then
    echo "REQUIRE_SYNTHETIC=1 but SYNTHETIC_DATASETS is empty. Add cardinality dataset configs first." >&2
    exit 3
  fi

  job_index=0
  for dataset in ${ALL_DATASETS}; do
    if ! dataset_config_exists "${dataset}"; then
      echo "SKIP missing dataset config: ${dataset}" >&2
      continue
    fi
    for model in ${MODELS}; do
      for feature_map in ${FEATURE_MAPS}; do
        for kernel_dim in ${KERNEL_DIMS}; do
          for depth in ${DEPTHS}; do
            for seed in ${SEEDS}; do
              gpu_id="$(gpu_for_job "${job_index}")"
              job_index=$((job_index + 1))
              if [[ "${MAX_PARALLEL}" -eq 1 ]]; then
                run_topobench_one "${model}" "${dataset}" "${feature_map}" "${kernel_dim}" "${depth}" "${seed}" "${gpu_id}"
              else
                wait_for_slot
                run_topobench_one "${model}" "${dataset}" "${feature_map}" "${kernel_dim}" "${depth}" "${seed}" "${gpu_id}" &
              fi
            done
          done
        done
      done
    done
  done
  wait
fi

job_index=0
if [[ "${RUN_BREC}" == "1" ]]; then
  for model in ${BREC_MODELS}; do
    for feature_map in ${FEATURE_MAPS}; do
      for kernel_dim in ${KERNEL_DIMS}; do
        for seed in ${SEEDS}; do
          gpu_id="$(gpu_for_job "${job_index}")"
          job_index=$((job_index + 1))
          if [[ "${MAX_PARALLEL}" -eq 1 ]]; then
            run_brec_one "BREC" "${BREC_PAIR_START}" "${BREC_PAIR_END}" "${model}" "${feature_map}" "${kernel_dim}" "${seed}" "${gpu_id}"
          else
            wait_for_slot
            run_brec_one "BREC" "${BREC_PAIR_START}" "${BREC_PAIR_END}" "${model}" "${feature_map}" "${kernel_dim}" "${seed}" "${gpu_id}" &
          fi
        done
      done
    done
  done
  wait
fi

job_index=0
if [[ "${RUN_SR25}" == "1" ]]; then
  for model in ${BREC_MODELS}; do
    for feature_map in ${FEATURE_MAPS}; do
      for kernel_dim in ${KERNEL_DIMS}; do
        for seed in ${SEEDS}; do
          gpu_id="$(gpu_for_job "${job_index}")"
          job_index=$((job_index + 1))
          if [[ "${MAX_PARALLEL}" -eq 1 ]]; then
            run_brec_one "SR25" "${SR25_PAIR_START}" "${SR25_PAIR_END}" "${model}" "${feature_map}" "${kernel_dim}" "${seed}" "${gpu_id}"
          else
            wait_for_slot
            run_brec_one "SR25" "${SR25_PAIR_START}" "${SR25_PAIR_END}" "${model}" "${feature_map}" "${kernel_dim}" "${seed}" "${gpu_id}" &
          fi
        done
      done
    done
  done
  wait
fi

echo "Finished E3. Manifest: ${MANIFEST}"
