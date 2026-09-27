#!/usr/bin/env bash
# ============================================================================
# CCMamba-K improvement ablation on graph-level tasks.
#
# Domains:
#   graph, hypergraph, simplicial, cell
#
# Methods:
#   base          : original K config with only depth/seed/dataset overrides
#   tuned         : hidden=128, lr=5e-4, proj_dropout=0.3
#   strong_kernel : larger kernel/state structural branch
#   low_dropout   : milder dropout regularization
#   high_dropout  : stronger dropout regularization
#   residual_high : stronger residual K mixing
#
# This script keeps one manifest per run and one log per
# domain/method/dataset/depth/seed.
# ============================================================================

set -u
set -o pipefail


CUDA_DEVICE="${CUDA_DEVICE:-0}"
CUDA_DEVICES="${CUDA_DEVICES:-${CUDA_DEVICE}}"
MAX_PARALLEL="${MAX_PARALLEL:-1}"

DOMAINS="${DOMAINS:-graph hypergraph simplicial cell}"
METHODS="${METHODS:-base tuned strong_kernel low_dropout high_dropout residual_high}"
DATASETS="${DATASETS:-graph/MUTAG graph/PROTEINS graph/IMDB-BINARY graph/IMDB-MULTI graph/NCI1 graph/NCI109}"
DEPTHS="${DEPTHS:-2}"
SEEDS="${SEEDS:-0 3 5 7 9}"

HIDDEN="${HIDDEN:-128}"
BATCH_SIZE="${BATCH_SIZE:-1}"
LR="${LR:-0.0005}"
MAX_EPOCHS="${MAX_EPOCHS:-500}"
MIN_EPOCHS="${MIN_EPOCHS:-50}"
CHECK_VAL_EVERY="${CHECK_VAL_EVERY:-5}"
PATIENCE="${PATIENCE:-10}"
RESULTS_ROOT="${RESULTS_ROOT:-${PROJECT_ROOT}/results/ccmamba_k_improvement_ablation}"

export WANDB_MODE="${WANDB_MODE:-disabled}"
export PROJECT_ROOT

CUDA_DEVICES_NORMALIZED="${CUDA_DEVICES//,/ }"
read -r -a GPU_IDS <<< "${CUDA_DEVICES_NORMALIZED}"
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

domain_model() {
  case "$1" in
    graph) echo "graph/gmamba_k" ;;
    hypergraph) echo "hypergraph/hypergraphmamba_k" ;;
    simplicial) echo "simplicial/smamba_k" ;;
    cell|cellular) echo "cell/ccmamba_k" ;;
    *) echo ""; return 1 ;;
  esac
}

domain_transform() {
  case "$1" in
    graph) echo "auto" ;;
    hypergraph) echo "exp_hypergraph/g2h_khop" ;;
    simplicial) echo "exp_simplicial/g2s_clique" ;;
    cell|cellular) echo "exp_cell/g2c_cycle" ;;
    *) echo ""; return 1 ;;
  esac
}

domain_depth_key() {
  case "$1" in
    graph) echo "model.backbone.num_layers" ;;
    hypergraph|simplicial|cell|cellular) echo "model.backbone.n_layers" ;;
    *) echo ""; return 1 ;;
  esac
}

domain_label() {
  case "$1" in
    graph) echo "CCMamba-K(graph)" ;;
    hypergraph) echo "CCMamba-K(hypergraph)" ;;
    simplicial) echo "CCMamba-K(simplex)" ;;
    cell|cellular) echo "CCMamba-K(cellular)" ;;
    *) echo "CCMamba-K($1)" ;;
  esac
}

append_method_overrides() {
  local -n override_array="$1"
  local domain="$2"
  local method="$3"

  case "${method}" in
    base)
      ;;
    tuned)
      override_array+=(
        "model.feature_encoder.out_channels=${HIDDEN}"
        "model.feature_encoder.proj_dropout=0.3"
        "optimizer.parameters.lr=${LR}"
      )
      ;;
    strong_kernel)
      override_array+=(
        "model.feature_encoder.out_channels=${HIDDEN}"
        "model.feature_encoder.proj_dropout=0.3"
        "optimizer.parameters.lr=${LR}"
        "model.backbone.kernel_dim=128"
        "model.backbone.structural_hidden=256"
        "model.backbone.residual_scale=0.7"
      )
      ;;
    low_dropout)
      override_array+=(
        "model.feature_encoder.out_channels=${HIDDEN}"
        "model.feature_encoder.proj_dropout=0.1"
        "optimizer.parameters.lr=${LR}"
        "model.backbone.dropout=0.1"
        "model.backbone.residual_scale=0.5"
      )
      ;;
    high_dropout)
      override_array+=(
        "model.feature_encoder.out_channels=${HIDDEN}"
        "model.feature_encoder.proj_dropout=0.4"
        "optimizer.parameters.lr=${LR}"
        "model.backbone.dropout=0.3"
        "model.backbone.residual_scale=0.5"
      )
      ;;
    residual_high)
      override_array+=(
        "model.feature_encoder.out_channels=${HIDDEN}"
        "model.feature_encoder.proj_dropout=0.3"
        "optimizer.parameters.lr=${LR}"
        "model.backbone.residual_scale=1.0"
      )
      ;;
    *)
      echo "Unknown method: ${method}" >&2
      return 1
      ;;
  esac

  case "${domain}:${method}" in
    hypergraph:base) ;;
    hypergraph:*)
      override_array+=("model.backbone.hidden_dim=${HIDDEN}")
      ;;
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
FAST_DEV_RUN=0
HYDRA_OVERRIDES=()
for arg in "$@"; do
  case "${arg}" in
    --dry-run) DRY_RUN=1 ;;
    --fast-dev-run) FAST_DEV_RUN=1 ;;
    *)
      HYDRA_OVERRIDES+=("${arg}")
      ;;
  esac
done

mkdir -p "${RESULTS_ROOT}/logs"
MANIFEST="${RESULTS_ROOT}/manifest.tsv"
printf "domain\tmethod\tmodel_label\tdataset\tmodel_config\ttransform\tdepth\tseed\tgpu\tstatus\tlog\n" > "${MANIFEST}"

cd "${PROJECT_ROOT}" || exit 1

run_one() {
  local domain="$1" method="$2" dataset="$3" depth="$4" seed="$5" gpu_id="$6"
  local model_config transform depth_key model_label dataset_name domain_name method_name results_model_name log_file

  model_config="$(domain_model "${domain}")" || return 2
  transform="$(domain_transform "${domain}")" || return 2
  depth_key="$(domain_depth_key "${domain}")" || return 2
  model_label="$(domain_label "${domain}")"
  dataset_name="$(safe_name "${dataset}")"
  domain_name="$(safe_name "${domain}")"
  method_name="$(safe_name "${method}")"
  results_model_name="$(echo "${model_label}_${method}_D${depth}" | tr '() -' '____')"
  log_file="${RESULTS_ROOT}/logs/${domain_name}_${method_name}_${dataset_name}_depth${depth}_seed${seed}.log"

  local cmd=(
    "${PYTHON_BIN}" -m topobench
    "model=${model_config}"
    "dataset=${dataset}"
    "seed=${seed}"
    "dataset.split_params.data_seed=${seed}"
    "dataset.dataloader_params.batch_size=${BATCH_SIZE}"
    "${depth_key}=${depth}"
    "++model.results_model_name=${results_model_name}"
    "trainer.max_epochs=${MAX_EPOCHS}"
    "trainer.min_epochs=${MIN_EPOCHS}"
    "trainer.check_val_every_n_epoch=${CHECK_VAL_EVERY}"
    "callbacks.early_stopping.patience=${PATIENCE}"
    "logger=csv"
    "hydra.run.dir=${RESULTS_ROOT}/${domain_name}/${method_name}/${dataset_name}/depth_${depth}/seed_${seed}"
    "hydra.sweep.dir=${RESULTS_ROOT}/${domain_name}/${method_name}/${dataset_name}/depth_${depth}/multiruns"
  )

  if [[ "${transform}" != "auto" ]]; then
    cmd+=("transforms=${transform}")
  fi
  append_method_overrides cmd "${domain}" "${method}" || return 2
  if [[ "${FAST_DEV_RUN}" -eq 1 ]]; then
    cmd+=("+trainer.fast_dev_run=true")
  fi
  if [[ "${#HYDRA_OVERRIDES[@]}" -gt 0 ]]; then
    cmd+=("${HYDRA_OVERRIDES[@]}")
  fi

  echo "RUN domain=${domain} method=${method} dataset=${dataset} depth=${depth} seed=${seed} gpu=${gpu_id}"
  if [[ "${DRY_RUN}" -eq 1 ]]; then
    printf 'CUDA_VISIBLE_DEVICES=%q ' "${gpu_id}"
    printf '%q ' "${cmd[@]}"
    printf '\n'
    printf "%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\tdry-run\t%s\n" \
      "${domain}" "${method}" "${model_label}" "${dataset}" "${model_config}" "${transform}" "${depth}" "${seed}" "${gpu_id}" "${log_file}" >> "${MANIFEST}"
    return 0
  fi

  local status
  if CUDA_VISIBLE_DEVICES="${gpu_id}" "${cmd[@]}" > "${log_file}" 2>&1; then
    status=complete
  else
    status=failed
  fi
  printf "%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n" \
    "${domain}" "${method}" "${model_label}" "${dataset}" "${model_config}" "${transform}" "${depth}" "${seed}" "${gpu_id}" "${status}" "${log_file}" >> "${MANIFEST}"
}

echo "PROJECT_ROOT=${PROJECT_ROOT}"
echo "RESULTS_ROOT=${RESULTS_ROOT}"
echo "DOMAINS=${DOMAINS}"
echo "METHODS=${METHODS}"
echo "DATASETS=${DATASETS}"
echo "DEPTHS=${DEPTHS} SEEDS=${SEEDS}"
echo "HIDDEN=${HIDDEN} LR=${LR} BATCH_SIZE=${BATCH_SIZE}"
echo "CUDA_DEVICES=${CUDA_DEVICES_NORMALIZED} MAX_PARALLEL=${MAX_PARALLEL}"

job_index=0
for domain in ${DOMAINS}; do
  for method in ${METHODS}; do
    for dataset in ${DATASETS}; do
      for depth in ${DEPTHS}; do
        for seed in ${SEEDS}; do
          gpu_id="$(gpu_for_job "${job_index}")"
          job_index=$((job_index + 1))
          if [[ "${DRY_RUN}" -eq 1 || "${MAX_PARALLEL}" -eq 1 ]]; then
            run_one "${domain}" "${method}" "${dataset}" "${depth}" "${seed}" "${gpu_id}"
          else
            wait_for_slot
            run_one "${domain}" "${method}" "${dataset}" "${depth}" "${seed}" "${gpu_id}" &
          fi
        done
      done
    done
  done
done

wait
echo "Finished. Manifest: ${MANIFEST}"
