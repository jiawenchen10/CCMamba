#!/usr/bin/env bash
# Component ablations for CCMamba-S on graph classification datasets.
# Domains: graph, hypergraph, simplicial, cell. Uses copied ablation-only
# model/config files so the main experiments are untouched.

set -u
set -o pipefail

 
CUDA_DEVICE="${CUDA_DEVICE:-0}"
CUDA_DEVICES="${CUDA_DEVICES:-${CUDA_DEVICE}}"
MAX_PARALLEL="${MAX_PARALLEL:-1}"
SEEDS="${SEEDS:-0}"
DEPTHS="${DEPTHS:-2}"
HIDDEN="${HIDDEN:-32}"
BATCH_SIZE="${BATCH_SIZE:-1}"
LR="${LR:-0.001}"
MAX_EPOCHS="${MAX_EPOCHS:-500}"
MIN_EPOCHS="${MIN_EPOCHS:-50}"
CHECK_VAL_EVERY="${CHECK_VAL_EVERY:-5}"
PATIENCE="${PATIENCE:-10}"
RESULTS_ROOT="${RESULTS_ROOT:-${PROJECT_ROOT}/results/ccmamba_component_ablation}"

DOMAINS="${DOMAINS:-cell}"
GRAPH_CLASSIFICATION_DATASETS="${GRAPH_CLASSIFICATION_DATASETS:-graph/MUTAG graph/PROTEINS graph/IMDB-BINARY graph/IMDB-MULTI graph/NCI1 graph/NCI109}"
DATASETS="${DATASETS:-${GRAPH_CLASSIFICATION_DATASETS}}"
VARIANTS="${VARIANTS:-full no_bimamba forward_only no_selection no_inter_rank no_residual_ffn}"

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

domain_model() {
  case "$1" in
    graph) echo "graph/gmamba_ablation" ;;
    hypergraph) echo "hypergraph/hypergraphmamba_ablation" ;;
    simplicial) echo "simplicial/smamba_ablation" ;;
    cell) echo "cell/ccmamba_ablation" ;;
    *) echo ""; return 1 ;;
  esac
}

domain_transform() {
  case "$1" in
    graph) echo "no_transform" ;;
    hypergraph) echo "exp_hypergraph/g2h_khop" ;;
    simplicial) echo "exp_simplicial/g2s_clique" ;;
    cell) echo "exp_cell/g2c_cycle" ;;
    *) echo ""; return 1 ;;
  esac
}

domain_depth_key() {
  case "$1" in
    graph) echo "model.backbone.num_layers" ;;
    hypergraph|simplicial|cell) echo "model.backbone.n_layers" ;;
    *) echo ""; return 1 ;;
  esac
}

domain_hidden_overrides() {
  case "$1" in
    graph|simplicial|cell)
      echo "model.feature_encoder.out_channels=${HIDDEN}" ;;
    hypergraph)
      echo "model.feature_encoder.out_channels=${HIDDEN} model.backbone.hidden_dim=${HIDDEN}" ;;
    *) return 1 ;;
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
for arg in "$@"; do
  case "${arg}" in
    --dry-run) DRY_RUN=1 ;;
    --fast-dev-run) FAST_DEV_RUN=1 ;;
  esac
done

mkdir -p "${RESULTS_ROOT}/logs"
MANIFEST="${RESULTS_ROOT}/manifest.tsv"
printf "domain\tdataset\tvariant\tmodel_config\ttransform\tdepth\tseed\tgpu\tstatus\tlog\n" > "${MANIFEST}"

cd "${PROJECT_ROOT}" || exit 1

run_one() {
  local domain="$1" dataset="$2" variant="$3" depth="$4" seed="$5" gpu_id="$6"
  local model_config transform depth_key dataset_name variant_name variant_slug log_file
  model_config="$(domain_model "${domain}")" || return 2
  transform="$(domain_transform "${domain}")" || return 2
  depth_key="$(domain_depth_key "${domain}")" || return 2
  dataset_name="$(safe_name "${dataset}")"
  variant_name="$(variant_label "${variant}")"
  variant_slug="$(safe_name "${variant}")"
  log_file="${RESULTS_ROOT}/logs/${domain}_${dataset_name}_${variant_slug}_depth${depth}_seed${seed}.log"

  local cmd=(
    "${PYTHON_BIN}" -m topobench
    "model=${model_config}"
    "dataset=${dataset}"
    "transforms=${transform}"
    "seed=${seed}"
    "dataset.split_params.data_seed=${seed}"
    "dataset.dataloader_params.batch_size=${BATCH_SIZE}"
    "model.feature_encoder.proj_dropout=0.3"
    "${depth_key}=${depth}"
    "model.backbone.variant=${variant}"
    "++model.results_model_name=CCMamba-S-${domain}-${variant_slug}"
    "optimizer.parameters.lr=${LR}"
    "trainer.max_epochs=${MAX_EPOCHS}"
    "trainer.min_epochs=${MIN_EPOCHS}"
    "trainer.check_val_every_n_epoch=${CHECK_VAL_EVERY}"
    "callbacks.early_stopping.patience=${PATIENCE}"
    "logger=csv"
    "hydra.run.dir=${RESULTS_ROOT}/${domain}/${dataset_name}/${variant_slug}/depth_${depth}/seed_${seed}"
    "hydra.sweep.dir=${RESULTS_ROOT}/${domain}/${dataset_name}/${variant_slug}/depth_${depth}/multiruns"
  )

  if [[ "${domain}" == "simplicial" || "${domain}" == "cell" ]]; then
    if [[ "${variant}" == "no_inter_rank" ]]; then
      cmd+=("model.backbone_wrapper.disable_inter_rank=true" "model.readout.readout_name=NoReadOut")
    else
      cmd+=("model.backbone_wrapper.disable_inter_rank=false")
    fi
  fi
  for override in $(domain_hidden_overrides "${domain}"); do
    cmd+=("${override}")
  done
  if [[ "${FAST_DEV_RUN}" -eq 1 ]]; then
    cmd+=("+trainer.fast_dev_run=true")
  fi

  echo "RUN domain=${domain} dataset=${dataset} variant=${variant_name} depth=${depth} seed=${seed} gpu=${gpu_id}"
  if [[ "${DRY_RUN}" -eq 1 ]]; then
    printf 'CUDA_VISIBLE_DEVICES=%q ' "${gpu_id}"; printf '%q ' "${cmd[@]}"; printf '\n'
    printf "%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\tdry-run\t%s\n" \
      "${domain}" "${dataset}" "${variant_name}" "${model_config}" "${transform}" "${depth}" "${seed}" "${gpu_id}" "${log_file}" >> "${MANIFEST}"
    return 0
  fi

  local status
  if CUDA_VISIBLE_DEVICES="${gpu_id}" "${cmd[@]}" > "${log_file}" 2>&1; then
    status=complete
  else
    status=failed
  fi
  printf "%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n" \
    "${domain}" "${dataset}" "${variant_name}" "${model_config}" "${transform}" "${depth}" "${seed}" "${gpu_id}" "${status}" "${log_file}" >> "${MANIFEST}"
}

echo "PROJECT_ROOT=${PROJECT_ROOT}"
echo "RESULTS_ROOT=${RESULTS_ROOT}"
echo "CUDA_DEVICE=${CUDA_DEVICE}"
echo "CUDA_DEVICES=${CUDA_DEVICES_NORMALIZED} MAX_PARALLEL=${MAX_PARALLEL}"
echo "DOMAINS=${DOMAINS}"
echo "DATASETS=${DATASETS}"
echo "VARIANTS=${VARIANTS}"
echo "DEPTHS=${DEPTHS} SEEDS=${SEEDS}"
echo "To run the full four-domain grid, pass DOMAINS, DATASETS, SEEDS, CUDA_DEVICE and MAX_PARALLEL explicitly."

job_index=0
for domain in ${DOMAINS}; do
  for dataset in ${DATASETS}; do
    for variant in ${VARIANTS}; do
      for depth in ${DEPTHS}; do
        for seed in ${SEEDS}; do
          gpu_id="$(gpu_for_job "${job_index}")"
          job_index=$((job_index + 1))
          if [[ "${DRY_RUN}" -eq 1 || "${MAX_PARALLEL}" -eq 1 ]]; then
            run_one "${domain}" "${dataset}" "${variant}" "${depth}" "${seed}" "${gpu_id}"
          else
            wait_for_slot
            run_one "${domain}" "${dataset}" "${variant}" "${depth}" "${seed}" "${gpu_id}" &
          fi
        done
      done
    done
  done
done

wait
echo "Finished. Manifest: ${MANIFEST}"
