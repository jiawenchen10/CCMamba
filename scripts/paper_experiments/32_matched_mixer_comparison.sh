#!/usr/bin/env bash
set -u
set -o pipefail

# Matched comparison of equivariant intra-rank mixers.
# Runs the same high-order structures, rank features, inter-rank fusion,
# hidden dimension, depth, and optimizer while changing only
# model.backbone.mixer_type.

PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
if [[ -z "${PYTHON_BIN:-}" ]]; then
  if [[ -x "/home/ubuntu/.conda/envs/eqmb/bin/python" ]]; then
    PYTHON_BIN="/home/ubuntu/.conda/envs/eqmb/bin/python"
  else
    PYTHON_BIN="python"
  fi
fi
CUDA_DEVICES="${CUDA_DEVICES:-0}"
MAX_PARALLEL="${MAX_PARALLEL:-1}"
SEEDS="${SEEDS:-0 3 5 7 9}"
MIXERS="${MIXERS:-incidence_mp gated_incidence_mp incidence_softmax incidence_kernel_attn ccmamba_k}"
BENCHMARKS="${BENCHMARKS:-MUTAG Cora MANTRA_NAME}"

HIDDEN="${HIDDEN:-128}"
DEPTH_CELL="${DEPTH_CELL:-2}"
DEPTH_SIMPLICIAL="${DEPTH_SIMPLICIAL:-1}"
BATCH_SIZE="${BATCH_SIZE:-1}"
LR="${LR:-0.0005}"
MAX_EPOCHS="${MAX_EPOCHS:-500}"
MIN_EPOCHS="${MIN_EPOCHS:-50}"
CHECK_VAL_EVERY="${CHECK_VAL_EVERY:-5}"
PATIENCE="${PATIENCE:-10}"
KERNEL_DIM="${KERNEL_DIM:-64}"
STRUCTURAL_HIDDEN="${STRUCTURAL_HIDDEN:-128}"
RESULTS_ROOT="${RESULTS_ROOT:-${PROJECT_ROOT}/results/32_matched_mixer_comparison}"

export WANDB_MODE="${WANDB_MODE:-disabled}"
export PYTHONPATH="${PROJECT_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export MANTRA_SUBSET_SIZE="${MANTRA_SUBSET_SIZE:-4000}"
export MANTRA_SUBSET_SEED="${MANTRA_SUBSET_SEED:-0}"
export MANTRA_SUBSET_INDEX="${MANTRA_SUBSET_INDEX:-0}"

DRY_RUN=0
for arg in "$@"; do
  case "${arg}" in
    --dry-run) DRY_RUN=1 ;;
  esac
done

CUDA_DEVICES_NORMALIZED="${CUDA_DEVICES//,/ }"
read -r -a GPU_IDS <<< "${CUDA_DEVICES_NORMALIZED}"
if [[ "${#GPU_IDS[@]}" -eq 0 ]]; then
  echo "CUDA_DEVICES is empty; set CUDA_DEVICES='0 1 2 3'." >&2
  exit 2
fi

safe_name() {
  echo "$1" | tr '/:' '__'
}

benchmark_spec() {
  case "$1" in
    MUTAG)
      echo "MUTAG graph/MUTAG cell/matched_mixer exp_cell/g2c_cycle ${DEPTH_CELL}"
      ;;
    PROTEINS)
      echo "PROTEINS graph/PROTEINS cell/matched_mixer exp_cell/g2c_cycle ${DEPTH_CELL}"
      ;;
    NCI1)
      echo "NCI1 graph/NCI1 cell/matched_mixer exp_cell/g2c_cycle ${DEPTH_CELL}"
      ;;
    NCI109)
      echo "NCI109 graph/NCI109 cell/matched_mixer exp_cell/g2c_cycle ${DEPTH_CELL}"
      ;;
    IMDB_BINARY)
      echo "IMDB_BINARY graph/IMDB-BINARY cell/matched_mixer exp_cell/g2c_cycle ${DEPTH_CELL}"
      ;;
    Cora)
      echo "Cora graph/cocitation_cora cell/matched_mixer exp_cell/g2c_cycle ${DEPTH_CELL}"
      ;;
    CiteSeer)
      echo "CiteSeer graph/cocitation_citeseer cell/matched_mixer exp_cell/g2c_cycle ${DEPTH_CELL}"
      ;;
    PubMed)
      echo "PubMed graph/cocitation_pubmed cell/matched_mixer exp_cell/g2c_cycle ${DEPTH_CELL}"
      ;;
    MANTRA_NAME)
      echo "MANTRA_NAME simplicial/mantra_name_subset simplicial/matched_mixer auto ${DEPTH_SIMPLICIAL}"
      ;;
    MANTRA_GENUS)
      echo "MANTRA_GENUS simplicial/mantra_genus_subset simplicial/matched_mixer auto ${DEPTH_SIMPLICIAL}"
      ;;
    MANTRA_ORIENTATION)
      echo "MANTRA_ORIENTATION simplicial/mantra_orientation_subset simplicial/matched_mixer auto ${DEPTH_SIMPLICIAL}"
      ;;
    MANTRA_BETTI)
      echo "MANTRA_BETTI simplicial/mantra_betti_numbers_subset simplicial/matched_mixer auto ${DEPTH_SIMPLICIAL}"
      ;;
    *)
      echo "Unknown benchmark: $1" >&2
      return 1
      ;;
  esac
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

mkdir -p "${RESULTS_ROOT}/logs"
MANIFEST="${RESULTS_ROOT}/manifest.tsv"
if [[ ! -f "${MANIFEST}" ]]; then
  printf "benchmark\tmixer\tdataset\tmodel\ttransform\tdepth\tseed\tgpu\tstatus\tlog\n" > "${MANIFEST}"
fi

cd "${PROJECT_ROOT}" || exit 1

run_one() {
  local benchmark="$1" mixer="$2" dataset="$3" model="$4" transform="$5" depth="$6" seed="$7" gpu_id="$8"
  local benchmark_name mixer_name dataset_name log_file status
  benchmark_name="$(safe_name "${benchmark}")"
  mixer_name="$(safe_name "${mixer}")"
  dataset_name="$(safe_name "${dataset}")"
  log_file="${RESULTS_ROOT}/logs/${benchmark_name}_${mixer_name}_seed${seed}.log"

  local cmd=(
    "${PYTHON_BIN}" -m topobench
    "dataset=${dataset}"
    "model=${model}"
    "seed=${seed}"
    "dataset.split_params.data_seed=${seed}"
    "dataset.dataloader_params.batch_size=${BATCH_SIZE}"
    "model.feature_encoder.out_channels=${HIDDEN}"
    "model.backbone.mixer_type=${mixer}"
    "model.backbone.kernel_dim=${KERNEL_DIM}"
    "model.backbone.structural_hidden=${STRUCTURAL_HIDDEN}"
    "optimizer.parameters.lr=${LR}"
    "trainer.max_epochs=${MAX_EPOCHS}"
    "trainer.min_epochs=${MIN_EPOCHS}"
    "trainer.check_val_every_n_epoch=${CHECK_VAL_EVERY}"
    "callbacks.early_stopping.patience=${PATIENCE}"
    "logger=csv"
    "+results_root=${RESULTS_ROOT}/metrics"
    "++model.results_model_name=MatchedMixer_${mixer_name}_${benchmark_name}"
    "hydra.run.dir=${RESULTS_ROOT}/hydra/${benchmark_name}/${mixer_name}/seed_${seed}"
    "hydra.sweep.dir=${RESULTS_ROOT}/hydra/${benchmark_name}/${mixer_name}/multiruns"
  )
  if [[ "${model}" == cell/* ]]; then
    cmd+=("model.backbone.n_layers=${depth}")
  else
    cmd+=("model.backbone.n_layers=${depth}")
  fi
  if [[ "${transform}" != "auto" ]]; then
    cmd+=("transforms=${transform}")
  fi
  case "${dataset}" in
    simplicial/mantra_*) cmd+=("model.readout.readout_name=NoReadOut") ;;
  esac

  echo "RUN benchmark=${benchmark} mixer=${mixer} dataset=${dataset} seed=${seed} gpu=${gpu_id}"
  if [[ "${DRY_RUN}" -eq 1 ]]; then
    printf 'CUDA_VISIBLE_DEVICES=%q ' "${gpu_id}"; printf '%q ' "${cmd[@]}"; printf '\n'
    printf "%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\tdry-run\t%s\n" \
      "${benchmark}" "${mixer}" "${dataset}" "${model}" "${transform}" "${depth}" "${seed}" "${gpu_id}" "${log_file}" >> "${MANIFEST}"
    return 0
  fi

  if CUDA_VISIBLE_DEVICES="${gpu_id}" "${cmd[@]}" > "${log_file}" 2>&1; then
    status="complete"
  else
    status="failed"
  fi
  printf "%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n" \
    "${benchmark}" "${mixer}" "${dataset}" "${model}" "${transform}" "${depth}" "${seed}" "${gpu_id}" "${status}" "${log_file}" >> "${MANIFEST}"
}

job_index=0
for benchmark_key in ${BENCHMARKS}; do
  read -r benchmark dataset model transform depth <<< "$(benchmark_spec "${benchmark_key}")"
  echo "===== BENCHMARK ${benchmark} dataset=${dataset} model=${model} ====="
  for mixer in ${MIXERS}; do
    for seed in ${SEEDS}; do
      gpu_id="$(gpu_for_job "${job_index}")"; job_index=$((job_index + 1))
      if [[ "${DRY_RUN}" -eq 1 || "${MAX_PARALLEL}" -eq 1 ]]; then
        run_one "${benchmark}" "${mixer}" "${dataset}" "${model}" "${transform}" "${depth}" "${seed}" "${gpu_id}"
      else
        wait_for_slot
        run_one "${benchmark}" "${mixer}" "${dataset}" "${model}" "${transform}" "${depth}" "${seed}" "${gpu_id}" &
      fi
    done
  done
  wait
  echo "===== FINISHED BENCHMARK ${benchmark} ====="
done

echo "Finished matched mixer runs. Manifest: ${MANIFEST}"
echo "After runs finish, build the table with:"
echo "  ${PYTHON_BIN} scripts/paper_experiments/32_collect_matched_mixer_table.py --results-root ${RESULTS_ROOT}"
