#!/usr/bin/env bash
set -u
set -o pipefail

# Four-way ablation of a_(sigma,tau) for graph-domain CCMamba-K.
# Every setting except gate_mode is shared across variants.

PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-python}"
CUDA_DEVICES="${CUDA_DEVICES:-0}"
MAX_PARALLEL="${MAX_PARALLEL:-1}"

RUN_TOPOBENCH="${RUN_TOPOBENCH:-1}"
RUN_BREC="${RUN_BREC:-1}"
RUN_SR25="${RUN_SR25:-1}"

MODEL="${MODEL:-graph/gmamba_k}"
DATASETS="${DATASETS:-graph/MUTAG graph/PROTEINS graph/IMDB-BINARY graph/IMDB-MULTI graph/cocitation_cora graph/cocitation_citeseer graph/minesweeper graph/CSL}"
GATE_MODES="${GATE_MODES:-uniform structural dynamic full}"
SEEDS="${SEEDS:-0 3 5 7 9}"

DEPTH="${DEPTH:-2}"
HIDDEN="${HIDDEN:-64}"
KERNEL_DIM="${KERNEL_DIM:-32}"
FEATURE_MAP="${FEATURE_MAP:-elu_plus_one}"
BATCH_SIZE="${BATCH_SIZE:-32}"
LR="${LR:-0.001}"
MAX_EPOCHS="${MAX_EPOCHS:-300}"
MIN_EPOCHS="${MIN_EPOCHS:-30}"
CHECK_VAL_EVERY="${CHECK_VAL_EVERY:-5}"
PATIENCE="${PATIENCE:-10}"

BREC_DEVICE="${BREC_DEVICE:-cuda:0}"
BREC_EPOCHS="${BREC_EPOCHS:-20}"
BREC_PAIR_START="${BREC_PAIR_START:-0}"
BREC_PAIR_END="${BREC_PAIR_END:-400}"
SR25_PAIR_START="${SR25_PAIR_START:-60}"
SR25_PAIR_END="${SR25_PAIR_END:-160}"

RESULTS_ROOT="${RESULTS_ROOT:-${PROJECT_ROOT}/results/32_gate_expressivity_ablation}"
EXTRA_ARGS="${EXTRA_ARGS:-}"
BREC_EXTRA_ARGS="${BREC_EXTRA_ARGS:-}"
export WANDB_MODE="${WANDB_MODE:-disabled}"

CUDA_DEVICES_NORMALIZED="${CUDA_DEVICES//,/ }"
read -r -a GPU_IDS <<< "${CUDA_DEVICES_NORMALIZED}"
if [[ "${#GPU_IDS[@]}" -eq 0 ]]; then
  echo "CUDA_DEVICES is empty." >&2
  exit 2
fi

mkdir -p "${RESULTS_ROOT}/logs"
MANIFEST="${RESULTS_ROOT}/manifest.tsv"
printf "benchmark\tmodel\tdataset\tgate_mode\tseed\tgpu\tstatus\tlog\n" > "${MANIFEST}"
cd "${PROJECT_ROOT}" || exit 1

safe_name() {
  echo "$1" | tr '/:' '__'
}

gpu_for_job() {
  echo "${GPU_IDS[$(($1 % ${#GPU_IDS[@]}))]}"
}

wait_for_slot() {
  while [[ "$(jobs -pr | wc -l)" -ge "${MAX_PARALLEL}" ]]; do
    wait -n
  done
}

record() {
  printf "%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n" "$@" >> "${MANIFEST}"
}

run_topobench_one() {
  local dataset="$1" gate_mode="$2" seed="$3" gpu_id="$4"
  local dataset_name log_file status
  dataset_name="$(safe_name "${dataset}")"
  log_file="${RESULTS_ROOT}/logs/topobench_${dataset_name}_${gate_mode}_seed${seed}.log"
  local cmd=(
    "${PYTHON_BIN}" -m topobench
    "model=${MODEL}"
    "dataset=${dataset}"
    "seed=${seed}"
    "dataset.split_params.data_seed=${seed}"
    "model.backbone.num_layers=${DEPTH}"
    "model.feature_encoder.out_channels=${HIDDEN}"
    "model.backbone.gate_mode=${gate_mode}"
    "model.backbone.feature_map=${FEATURE_MAP}"
    "model.backbone.kernel_dim=${KERNEL_DIM}"
    "model.backbone.aggregate_mode=unnormalized"
    "model.backbone.use_layernorm=true"
    "optimizer.parameters.lr=${LR}"
    "dataset.dataloader_params.batch_size=${BATCH_SIZE}"
    "trainer.max_epochs=${MAX_EPOCHS}"
    "trainer.min_epochs=${MIN_EPOCHS}"
    "trainer.check_val_every_n_epoch=${CHECK_VAL_EVERY}"
    "callbacks.early_stopping.patience=${PATIENCE}"
    "logger=csv"
    "++model.results_model_name=GateAblation_${gate_mode}"
    "hydra.run.dir=${RESULTS_ROOT}/hydra/${dataset_name}/${gate_mode}/seed_${seed}"
  )
  if [[ -n "${EXTRA_ARGS}" ]]; then
    # shellcheck disable=SC2206
    cmd+=( ${EXTRA_ARGS} )
  fi

  if CUDA_VISIBLE_DEVICES="${gpu_id}" "${cmd[@]}" > "${log_file}" 2>&1; then
    status=success
  else
    status=failed
  fi
  record topobench "${MODEL}" "${dataset}" "${gate_mode}" "${seed}" "${gpu_id}" "${status}" "${log_file}"
}

run_pairwise_one() {
  local benchmark="$1" pair_start="$2" pair_end="$3" gate_mode="$4" seed="$5" gpu_id="$6"
  local log_file status output_dir
  log_file="${RESULTS_ROOT}/logs/${benchmark}_${gate_mode}_seed${seed}.log"
  output_dir="${RESULTS_ROOT}/${benchmark,,}/${gate_mode}"
  if CUDA_VISIBLE_DEVICES="${gpu_id}" "${PYTHON_BIN}" scripts/paper_experiments/26_brec_graph_expressiveness.py \
      --model ccmamba-k --seed "${seed}" --device "${BREC_DEVICE}" \
      --epochs "${BREC_EPOCHS}" --pair-start "${pair_start}" --pair-end "${pair_end}" \
      --gate-mode "${gate_mode}" --feature-map "${FEATURE_MAP}" \
      --kernel-dim "${KERNEL_DIM}" --aggregate-mode unnormalized \
      --brec-root "${BREC_ROOT:-${PROJECT_ROOT}/data/BREC}" --output-dir "${output_dir}" \
      ${BREC_EXTRA_ARGS} > "${log_file}" 2>&1; then
    status=success
  else
    status=failed
  fi
  record "${benchmark}" ccmamba-k "pairs_${pair_start}_${pair_end}" "${gate_mode}" "${seed}" "${gpu_id}" "${status}" "${log_file}"
}

job_index=0
if [[ "${RUN_TOPOBENCH}" == "1" ]]; then
  for dataset in ${DATASETS}; do
    if [[ ! -f "${PROJECT_ROOT}/configs/dataset/${dataset}.yaml" ]]; then
      for gate_mode in ${GATE_MODES}; do
        for seed in ${SEEDS}; do
          record topobench "${MODEL}" "${dataset}" "${gate_mode}" "${seed}" - skipped_missing_config -
        done
      done
      echo "SKIP missing dataset config: ${dataset}" >&2
      continue
    fi
    for gate_mode in ${GATE_MODES}; do
      for seed in ${SEEDS}; do
        gpu_id="$(gpu_for_job "${job_index}")"
        job_index=$((job_index + 1))
        if [[ "${MAX_PARALLEL}" -eq 1 ]]; then
          run_topobench_one "${dataset}" "${gate_mode}" "${seed}" "${gpu_id}"
        else
          wait_for_slot
          run_topobench_one "${dataset}" "${gate_mode}" "${seed}" "${gpu_id}" &
        fi
      done
    done
  done
  wait
fi

for benchmark in BREC SR25; do
  run_flag="RUN_${benchmark}"
  if [[ "${!run_flag}" != "1" ]]; then
    continue
  fi
  if [[ "${benchmark}" == "BREC" ]]; then
    pair_start="${BREC_PAIR_START}"
    pair_end="${BREC_PAIR_END}"
  else
    pair_start="${SR25_PAIR_START}"
    pair_end="${SR25_PAIR_END}"
  fi
  for gate_mode in ${GATE_MODES}; do
    for seed in ${SEEDS}; do
      gpu_id="$(gpu_for_job "${job_index}")"
      job_index=$((job_index + 1))
      if [[ "${MAX_PARALLEL}" -eq 1 ]]; then
        run_pairwise_one "${benchmark}" "${pair_start}" "${pair_end}" "${gate_mode}" "${seed}" "${gpu_id}"
      else
        wait_for_slot
        run_pairwise_one "${benchmark}" "${pair_start}" "${pair_end}" "${gate_mode}" "${seed}" "${gpu_id}" &
      fi
    done
  done
  wait
done

echo "Finished gate ablation. Manifest: ${MANIFEST}"
