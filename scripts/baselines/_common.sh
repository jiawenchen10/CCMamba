#!/usr/bin/env bash
# Shared helpers for baseline run scripts.

set -u
set -o pipefail

PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-python}"
CUDA_DEVICE="${CUDA_DEVICE:-0}"
CUDA_DEVICES="${CUDA_DEVICES:-${CUDA_DEVICE}}"
export WANDB_MODE="${WANDB_MODE:-disabled}"
export PYTHONPATH="${PROJECT_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

MAX_PARALLEL="${MAX_PARALLEL:-1}"
SEEDS="${SEEDS:-0 3 5 7 9}"
DEPTHS="${DEPTHS:-2}"
HIDDEN="${HIDDEN:-128}"
BATCH_SIZE="${BATCH_SIZE:-1}"
LR="${LR:-0.0005}"
RESULTS_BASE="${RESULTS_BASE:-${PROJECT_ROOT}/results/baselines}"
MAX_EPOCHS="${MAX_EPOCHS:-500}"
MIN_EPOCHS="${MIN_EPOCHS:-50}"
CHECK_VAL_EVERY="${CHECK_VAL_EVERY:-5}"
PATIENCE="${PATIENCE:-10}"

GRAPH_DATASETS="${GRAPH_DATASETS:-graph/MUTAG graph/PROTEINS graph/IMDB-BINARY graph/IMDB-MULTI graph/roman_empire graph/amazon_ratings graph/minesweeper graph/cocitation_cora graph/cocitation_citeseer graph/cocitation_pubmed}"
HYPERGRAPH_DATASETS="${HYPERGRAPH_DATASETS:-hypergraph/allset_20newsW100 hypergraph/allset_mushroom hypergraph/dhg_house_committees hypergraph/dhg_modelnet40 hypergraph/dhg_ntu2012 hypergraph/dhg_walmart_trips hypergraph/dhg_bail hypergraph/dhg_credit hypergraph/dhg_german hypergraph/dhg_actor hypergraph/dhg_amazon hypergraph/dhg_pokec hypergraph/cocitation_cora hypergraph/cocitation_citeseer hypergraph/cocitation_pubmed hypergraph/coauthorship_cora hypergraph/coauthorship_dblp}"
SIMPLICIAL_DATASETS="${SIMPLICIAL_DATASETS:-simplicial/mantra_name_subset simplicial/mantra_genus_subset graph/pm25cc simplicial/manifold40}"

safe_name() {
  echo "$1" | tr '/:' '__'
}

read -r -a GPU_IDS <<< "${CUDA_DEVICES}"
if [[ "${#GPU_IDS[@]}" -eq 0 ]]; then
  echo "CUDA_DEVICES is empty; set CUDA_DEVICES='0 1 2 3' or CUDA_DEVICE=0" >&2
  exit 2
fi

gpu_for_job() {
  local job_index="$1"
  echo "${GPU_IDS[$((job_index % ${#GPU_IDS[@]}))]}"
}

DRY_RUN=0
for arg in "$@"; do
  case "${arg}" in
    --dry-run) DRY_RUN=1 ;;
  esac
done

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

dataset_batch_size() {
  local dataset="$1"
  case "${dataset}" in
    simplicial/manifold40) echo "${MANIFOLD40_BATCH_SIZE:-4}" ;;
    *) echo "${BATCH_SIZE}" ;;
  esac
}

depth_key_for_model() {
  local model="$1"
  case "${model}" in
    graph/gcn|graph/gin|graph/gat) echo "model.backbone.num_layers" ;;
    cell/*) echo "model.backbone.n_layers" ;;
    simplicial/*) echo "model.backbone.n_layers" ;;
    hypergraph/*) echo "model.backbone.n_layers" ;;
    *) echo "model.backbone.n_layers" ;;
  esac
}

transform_for_dataset() {
  local dataset="$1"
  if [[ "${TRANSFORM}" != "auto" ]]; then
    echo "${TRANSFORM}"
    return
  fi
  case "${dataset}" in
    graph/IMDB-BINARY|graph/IMDB-MULTI)
      echo "${TRANSFORM_WITH_DEGREE_FEATURES:-${TRANSFORM_DEFAULT:-auto}}"
      ;;
    graph/pm25cc)
      echo "${PM25CC_TRANSFORM:-${TRANSFORM_DEFAULT:-auto}}"
      ;;
    simplicial/manifold40)
      echo "dataset_defaults/manifold40"
      ;;
    *)
      echo "${TRANSFORM_DEFAULT:-auto}"
      ;;
  esac
}

run_baseline_matrix() {
  : "${MODELS:?MODELS is required}"
  : "${DATASETS:?DATASETS is required}"
  : "${RESULTS_ROOT:?RESULTS_ROOT is required}"

  cd "${PROJECT_ROOT}" || exit 1
  mkdir -p "${RESULTS_ROOT}/logs"
  local manifest="${RESULTS_ROOT}/manifest.tsv"
  printf "dataset\tmodel\tdepth\tseed\tgpu\tstatus\tlog\n" > "${manifest}"

  echo "PROJECT_ROOT=${PROJECT_ROOT}"
  echo "MODELS=${MODELS}"
  echo "TRANSFORM=${TRANSFORM:-auto}"
  echo "DATASETS=${DATASETS}"
  echo "DEPTHS=${DEPTHS} SEEDS=${SEEDS}"
  echo "CUDA_DEVICES=${CUDA_DEVICES} MAX_PARALLEL=${MAX_PARALLEL}"

  local job_index=0
  local model dataset depth seed gpu_id
  for model in ${MODELS}; do
    for dataset in ${DATASETS}; do
      for depth in ${DEPTHS}; do
        for seed in ${SEEDS}; do
          gpu_id="$(gpu_for_job "${job_index}")"
          job_index=$((job_index + 1))
          if [[ "${DRY_RUN}" -eq 1 || "${MAX_PARALLEL}" -eq 1 ]]; then
            run_one_baseline "${model}" "${dataset}" "${depth}" "${seed}" "${gpu_id}" "${manifest}"
          else
            wait_for_slot
            run_one_baseline "${model}" "${dataset}" "${depth}" "${seed}" "${gpu_id}" "${manifest}" &
          fi
        done
      done
    done
  done
  wait
  echo "Finished. Manifest: ${manifest}"
}

run_one_baseline() {
  local model="$1" dataset="$2" depth="$3" seed="$4" gpu_id="$5" manifest="$6"
  local model_name dataset_name log_file batch_size transform_config depth_key
  model_name="$(safe_name "${model}")"
  dataset_name="$(safe_name "${dataset}")"
  log_file="${RESULTS_ROOT}/logs/${model_name}_${dataset_name}_depth${depth}_seed${seed}.log"
  batch_size="$(dataset_batch_size "${dataset}")"
  transform_config="$(transform_for_dataset "${dataset}")"
  depth_key="$(depth_key_for_model "${model}")"

  local cmd=(
    "${PYTHON_BIN}" -m topobench
    "model=${model}"
    "dataset=${dataset}"
    "seed=${seed}"
    "dataset.split_params.data_seed=${seed}"
    "dataset.dataloader_params.batch_size=${batch_size}"
    "model.feature_encoder.out_channels=${HIDDEN}"
    "model.feature_encoder.proj_dropout=${PROJ_DROPOUT:-0.3}"
    "${depth_key}=${depth}"
    "optimizer.parameters.lr=${LR}"
    "trainer.max_epochs=${MAX_EPOCHS}"
    "trainer.min_epochs=${MIN_EPOCHS}"
    "trainer.check_val_every_n_epoch=${CHECK_VAL_EVERY}"
    "callbacks.early_stopping.patience=${PATIENCE}"
    "logger=csv"
    "hydra.run.dir=${RESULTS_ROOT}/${model_name}/${dataset_name}/depth_${depth}/seed_${seed}"
    "hydra.sweep.dir=${RESULTS_ROOT}/${model_name}/${dataset_name}/depth_${depth}/multiruns"
  )
  if [[ "${transform_config}" != "auto" ]]; then
    cmd+=("transforms=${transform_config}")
  fi
  case "${dataset}" in
    simplicial/mantra_*) cmd+=("model.readout.readout_name=NoReadOut") ;;
    graph/pm25cc) cmd+=("model.readout.readout_name=PropagateSignalDown") ;;
  esac

  echo "RUN model=${model} dataset=${dataset} depth=${depth} seed=${seed} gpu=${gpu_id} transforms=${transform_config}"
  if [[ "${DRY_RUN}" -eq 1 ]]; then
    printf 'CUDA_VISIBLE_DEVICES=%q ' "${gpu_id}"; printf '%q ' "${cmd[@]}"; printf '\n'
    printf "%s\t%s\t%s\t%s\t%s\tdry-run\t%s\n" "${dataset}" "${model}" "${depth}" "${seed}" "${gpu_id}" "${log_file}" >> "${manifest}"
    return 0
  fi

  local status
  if CUDA_VISIBLE_DEVICES="${gpu_id}" "${cmd[@]}" > "${log_file}" 2>&1; then
    status="complete"
  else
    status="failed"
  fi
  printf "%s\t%s\t%s\t%s\t%s\t%s\t%s\n" "${dataset}" "${model}" "${depth}" "${seed}" "${gpu_id}" "${status}" "${log_file}" >> "${manifest}"
}
