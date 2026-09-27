#!/usr/bin/env bash
set -u
set -o pipefail

# Four-way a_(sigma,tau) ablation on every graph-domain main-table dataset.
# All settings are shared across gate modes; only model.backbone.gate_mode changes.

PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
if [[ -n "${PYTHON_BIN:-}" ]]; then
  PYTHON_BIN="${PYTHON_BIN}"
elif [[ -x /home/ubuntu/.conda/envs/eqmb/bin/python ]]; then
  PYTHON_BIN=/home/ubuntu/.conda/envs/eqmb/bin/python
else
  PYTHON_BIN=python
fi

CUDA_DEVICES="${CUDA_DEVICES:-0,1}"
MAX_PARALLEL="${MAX_PARALLEL:-1}"
MODEL="${MODEL:-graph/gmamba_k}"
GATE_MODES="${GATE_MODES:-uniform structural dynamic full}"
SEEDS="${SEEDS:-0 3 5 7 9}"
DATASETS="${DATASETS:-graph/MUTAG graph/PROTEINS graph/IMDB-BINARY graph/IMDB-MULTI graph/roman_empire graph/amazon_ratings graph/minesweeper graph/cocitation_cora graph/cocitation_citeseer graph/cocitation_pubmed graph/CSL}"
RUN_BREC="${RUN_BREC:-1}"
RUN_SR25="${RUN_SR25:-1}"

DEPTH="${DEPTH:-2}"
HIDDEN="${HIDDEN:-64}"
KERNEL_DIM="${KERNEL_DIM:-32}"
FEATURE_MAP="${FEATURE_MAP:-elu_plus_one}"
BATCH_SIZE="${BATCH_SIZE:-128}"
LR="${LR:-0.001}"
MAX_EPOCHS="${MAX_EPOCHS:-300}"
MIN_EPOCHS="${MIN_EPOCHS:-30}"
CHECK_VAL_EVERY="${CHECK_VAL_EVERY:-5}"
PATIENCE="${PATIENCE:-10}"
RESULTS_ROOT="${RESULTS_ROOT:-${PROJECT_ROOT}/results/33_graph_main_table_gate_ablation/$(date +%Y%m%d_%H%M%S)}"
EXTRA_ARGS="${EXTRA_ARGS:-}"
BREC_ROOT="${BREC_ROOT:-${PROJECT_ROOT}/data/BREC}"
BREC_DEVICE="${BREC_DEVICE:-cuda:0}"
BREC_EPOCHS="${BREC_EPOCHS:-20}"
BREC_PAIR_START="${BREC_PAIR_START:-0}"
BREC_PAIR_END="${BREC_PAIR_END:-400}"
SR25_PAIR_START="${SR25_PAIR_START:-60}"
SR25_PAIR_END="${SR25_PAIR_END:-160}"

export WANDB_MODE="${WANDB_MODE:-disabled}"

DRY_RUN=0
for arg in "$@"; do
  case "${arg}" in
    --dry-run) DRY_RUN=1 ;;
    *) echo "Unknown argument: ${arg}" >&2; exit 2 ;;
  esac
done

CUDA_DEVICES_NORMALIZED="${CUDA_DEVICES//,/ }"
read -r -a GPU_IDS <<< "${CUDA_DEVICES_NORMALIZED}"
if [[ "${#GPU_IDS[@]}" -eq 0 ]]; then
  echo "CUDA_DEVICES is empty." >&2
  exit 2
fi
if [[ "${MAX_PARALLEL}" -lt 1 ]]; then
  echo "MAX_PARALLEL must be positive." >&2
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

set_dataset_hparams() {
  local dataset="$1"
  run_batch_size="${BATCH_SIZE}"
  run_lr="${LR}"
  run_hidden="${HIDDEN}"
  run_depth="${DEPTH}"
  run_dropout="0.1"
  run_max_epochs="${MAX_EPOCHS}"

  case "${dataset}" in
    graph/roman_empire)
      run_batch_size=1; run_lr=0.01; run_hidden=64; run_depth=2; run_dropout=0.5; run_max_epochs=1000 ;;
    graph/amazon_ratings)
      run_batch_size=1; run_lr=0.005; run_hidden=128; run_depth=3; run_dropout=0.25; run_max_epochs=1000 ;;
    graph/minesweeper)
      run_batch_size=1; run_lr=0.01; run_hidden=64; run_depth=2; run_dropout=0.25; run_max_epochs=1000 ;;
    graph/cocitation_cora)
      run_batch_size=1; run_lr=0.005; run_hidden=128; run_depth=2; run_dropout=0.5; run_max_epochs=1000 ;;
    graph/cocitation_citeseer)
      run_batch_size=1; run_lr=0.005; run_hidden=128; run_depth=2; run_dropout=0.25; run_max_epochs=1000 ;;
    graph/cocitation_pubmed)
      run_batch_size=1; run_lr=0.005; run_hidden=64; run_depth=2; run_dropout=0.5; run_max_epochs=1000 ;;
  esac
}

run_one() {
  local dataset="$1" gate_mode="$2" seed="$3" gpu_id="$4"
  local dataset_name log_file status
  set_dataset_hparams "${dataset}"
  dataset_name="$(safe_name "${dataset}")"
  log_file="${RESULTS_ROOT}/logs/${dataset_name}_${gate_mode}_seed${seed}.log"
  local cmd=(
    "${PYTHON_BIN}" -m topobench
    "model=${MODEL}"
    "dataset=${dataset}"
    "seed=${seed}"
    "dataset.split_params.data_seed=${seed}"
    "model.backbone.num_layers=${run_depth}"
    "model.feature_encoder.out_channels=${run_hidden}"
    "model.feature_encoder.proj_dropout=${run_dropout}"
    "model.backbone.dropout=${run_dropout}"
    "model.backbone.gate_mode=${gate_mode}"
    "++model.backbone.feature_map=${FEATURE_MAP}"
    "model.backbone.kernel_dim=${KERNEL_DIM}"
    "++model.backbone.aggregate_mode=unnormalized"
    "++model.backbone.use_layernorm=true"
    "optimizer.parameters.lr=${run_lr}"
    "dataset.dataloader_params.batch_size=${run_batch_size}"
    "trainer.max_epochs=${run_max_epochs}"
    "trainer.min_epochs=${MIN_EPOCHS}"
    "trainer.check_val_every_n_epoch=${CHECK_VAL_EVERY}"
    "callbacks.early_stopping.patience=${PATIENCE}"
    "logger=csv"
    "++model.results_model_name=CCMamba-K-${gate_mode}"
    "hydra.run.dir=${RESULTS_ROOT}/hydra/${dataset_name}/${gate_mode}/seed_${seed}"
  )
  if [[ -n "${EXTRA_ARGS}" ]]; then
    # shellcheck disable=SC2206
    cmd+=( ${EXTRA_ARGS} )
  fi

  if [[ "${DRY_RUN}" -eq 1 ]]; then
    printf 'CUDA_VISIBLE_DEVICES=%q ' "${gpu_id}"
    printf '%q ' "${cmd[@]}"
    printf '\n'
    record topobench "${MODEL}" "${dataset}" "${gate_mode}" "${seed}" "${gpu_id}" dry-run "${log_file}"
    return 0
  fi

  if CUDA_VISIBLE_DEVICES="${gpu_id}" "${cmd[@]}" > "${log_file}" 2>&1; then
    status=success
  else
    status=failed
  fi
  record topobench "${MODEL}" "${dataset}" "${gate_mode}" "${seed}" "${gpu_id}" "${status}" "${log_file}"
}

prepare_brec_data() {
  if [[ -f "${BREC_ROOT}/raw/brec_v3.npy" ]]; then
    return 0
  fi
  echo "Downloading BREC data to ${BREC_ROOT}"
  "${PYTHON_BIN}" - "${BREC_ROOT}" <<'PY'
from pathlib import Path
from sys import argv
from urllib.request import urlretrieve
from zipfile import ZipFile

root = Path(argv[1])
root.mkdir(parents=True, exist_ok=True)
archive = root / "BREC_data_all.zip"
urlretrieve("https://raw.githubusercontent.com/GraphPKU/BREC/Release/BREC_data_all.zip", archive)
(root / "raw").mkdir(exist_ok=True)
with ZipFile(archive) as bundle:
    bundle.extract("brec_v3.npy", root / "raw")
PY
}

run_pairwise_one() {
  local benchmark="$1" pair_start="$2" pair_end="$3" gate_mode="$4" seed="$5" gpu_id="$6"
  local log_file status output_dir
  log_file="${RESULTS_ROOT}/logs/${benchmark}_${gate_mode}_seed${seed}.log"
  output_dir="${RESULTS_ROOT}/${benchmark,,}/${gate_mode}"
  if [[ "${DRY_RUN}" -eq 1 ]]; then
    record "${benchmark}" ccmamba-k "pairs_${pair_start}_${pair_end}" "${gate_mode}" "${seed}" "${gpu_id}" dry-run "${log_file}"
    return 0
  fi
  if CUDA_VISIBLE_DEVICES="${gpu_id}" "${PYTHON_BIN}" scripts/paper_experiments/26_brec_graph_expressiveness.py \
      --model ccmamba-k --seed "${seed}" --device "${BREC_DEVICE}" \
      --epochs "${BREC_EPOCHS}" --pair-start "${pair_start}" --pair-end "${pair_end}" \
      --gate-mode "${gate_mode}" --feature-map "${FEATURE_MAP}" \
      --kernel-dim "${KERNEL_DIM}" --aggregate-mode unnormalized \
      --brec-root "${BREC_ROOT}" --output-dir "${output_dir}" > "${log_file}" 2>&1; then
    status=success
  else
    status=failed
  fi
  record "${benchmark}" ccmamba-k "pairs_${pair_start}_${pair_end}" "${gate_mode}" "${seed}" "${gpu_id}" "${status}" "${log_file}"
}

echo "RESULTS_ROOT=${RESULTS_ROOT}"
echo "DATASETS=${DATASETS}"
echo "GATE_MODES=${GATE_MODES}; SEEDS=${SEEDS}"
echo "CUDA_DEVICES=${CUDA_DEVICES_NORMALIZED}; MAX_PARALLEL=${MAX_PARALLEL}"
echo "RUN_BREC=${RUN_BREC}; RUN_SR25=${RUN_SR25}"

job_index=0
for dataset in ${DATASETS}; do
  if [[ ! -f "${PROJECT_ROOT}/configs/dataset/${dataset}.yaml" ]]; then
    echo "SKIP missing dataset config: ${dataset}" >&2
    for gate_mode in ${GATE_MODES}; do
      for seed in ${SEEDS}; do
        record topobench "${MODEL}" "${dataset}" "${gate_mode}" "${seed}" - skipped_missing_config -
      done
    done
    continue
  fi
  for gate_mode in ${GATE_MODES}; do
    for seed in ${SEEDS}; do
      gpu_id="$(gpu_for_job "${job_index}")"
      job_index=$((job_index + 1))
      if [[ "${MAX_PARALLEL}" -eq 1 || "${DRY_RUN}" -eq 1 ]]; then
        run_one "${dataset}" "${gate_mode}" "${seed}" "${gpu_id}"
      else
        wait_for_slot
        run_one "${dataset}" "${gate_mode}" "${seed}" "${gpu_id}" &
      fi
    done
  done
done
wait

if [[ "${DRY_RUN}" -eq 0 && ( "${RUN_BREC}" == "1" || "${RUN_SR25}" == "1" ) ]]; then
  prepare_brec_data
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
      if [[ "${MAX_PARALLEL}" -eq 1 || "${DRY_RUN}" -eq 1 ]]; then
        run_pairwise_one "${benchmark}" "${pair_start}" "${pair_end}" "${gate_mode}" "${seed}" "${gpu_id}"
      else
        wait_for_slot
        run_pairwise_one "${benchmark}" "${pair_start}" "${pair_end}" "${gate_mode}" "${seed}" "${gpu_id}" &
      fi
    done
  done
  wait
done

echo "Finished 33. Manifest: ${MANIFEST}"
echo "Summarize with: ${PYTHON_BIN} scripts/paper_experiments/ablation/summarize_32_gate_results.py --results-root ${RESULTS_ROOT}"
