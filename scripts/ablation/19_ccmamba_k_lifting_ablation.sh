#!/usr/bin/env bash
# ============================================================================
# CCMamba-K lifting ablation on graph-level tasks.
#
# Goal:
#   Test how different lifting methods affect CCMamba-K under four structures:
#   native graph, graph->hypergraph, graph->simplicial, and graph->cell.
#
# Defaults are intentionally conservative. Unsupported liftings are allowed to
# fail; each run still writes a manifest row and a per-run log file.
#
# Usage:
#   bash scripts/paper_experiments/ablation/19_ccmamba_k_lifting_ablation.sh
#
# Useful overrides:
#   DOMAINS="hypergraph simplicial cell" \
#   HYPERGRAPH_LIFTINGS="khop knn kernel" \
#   SIMPLICIAL_LIFTINGS="clique khop line dnd" \
#   CELL_LIFTINGS="cycle discrete_configuration_complex" \
#   DATASETS="graph/MUTAG graph/PROTEINS" \
#   SEEDS="0 3 5 7 9" \
#   bash scripts/paper_experiments/ablation/19_ccmamba_k_lifting_ablation.sh
# ============================================================================

set -u
set -o pipefail

CUDA_DEVICE="${CUDA_DEVICE:-0}"
CUDA_DEVICES="${CUDA_DEVICES:-${CUDA_DEVICE}}"
MAX_PARALLEL="${MAX_PARALLEL:-1}"

DOMAINS="${DOMAINS:-graph hypergraph simplicial cell}"
DATASETS="${DATASETS:-graph/MUTAG graph/PROTEINS graph/IMDB-BINARY graph/IMDB-MULTI graph/NCI1 graph/NCI109}"
DEPTHS="${DEPTHS:-2}"
SEEDS="${SEEDS:-0 3 5 7 9}"

# Lifting names map to configs/transforms/exp_<domain>/g2<domain>_<name>.yaml.
GRAPH_LIFTINGS="${GRAPH_LIFTINGS:-native}"
HYPERGRAPH_LIFTINGS="${HYPERGRAPH_LIFTINGS:-khop knn kernel expander_graph forman_ricci_curvature modularity_maximization mapper}"
SIMPLICIAL_LIFTINGS="${SIMPLICIAL_LIFTINGS:-clique khop graph_induced line dnd neighborhood_complex eccentricity latent_clique vietoris_rips}"
CELL_LIFTINGS="${CELL_LIFTINGS:-cycle discrete_configuration_complex}"

HIDDEN="${HIDDEN:-128}"
BATCH_SIZE="${BATCH_SIZE:-1}"
LR="${LR:-0.0005}"
MAX_EPOCHS="${MAX_EPOCHS:-500}"
MIN_EPOCHS="${MIN_EPOCHS:-50}"
CHECK_VAL_EVERY="${CHECK_VAL_EVERY:-5}"
PATIENCE="${PATIENCE:-10}"
RESULTS_ROOT="${RESULTS_ROOT:-${PROJECT_ROOT}/results/ccmamba_k_lifting_ablation}"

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

domain_label() {
  case "$1" in
    graph) echo "CCMamba-K(graph)" ;;
    hypergraph) echo "CCMamba-K(hypergraph)" ;;
    simplicial) echo "CCMamba-K(simplex)" ;;
    cell|cellular) echo "CCMamba-K(cellular)" ;;
    *) echo "CCMamba-K($1)" ;;
  esac
}

domain_depth_key() {
  case "$1" in
    graph) echo "model.backbone.num_layers" ;;
    hypergraph|simplicial|cell|cellular) echo "model.backbone.n_layers" ;;
    *) echo ""; return 1 ;;
  esac
}

domain_liftings() {
  case "$1" in
    graph) echo "${GRAPH_LIFTINGS}" ;;
    hypergraph) echo "${HYPERGRAPH_LIFTINGS}" ;;
    simplicial) echo "${SIMPLICIAL_LIFTINGS}" ;;
    cell|cellular) echo "${CELL_LIFTINGS}" ;;
    *) echo ""; return 1 ;;
  esac
}

lifting_transform() {
  local domain="$1"
  local lifting="$2"

  case "${domain}:${lifting}" in
    graph:native) echo "auto" ;;
    hypergraph:*) echo "exp_hypergraph/g2h_${lifting}" ;;
    simplicial:*) echo "exp_simplicial/g2s_${lifting}" ;;
    cell:*) echo "exp_cell/g2c_${lifting}" ;;
    cellular:*) echo "exp_cell/g2c_${lifting}" ;;
    *) echo ""; return 1 ;;
  esac
}

append_common_overrides() {
  local -n override_array="$1"
  local domain="$2"

  override_array+=(
    "model.feature_encoder.out_channels=${HIDDEN}"
    "model.feature_encoder.proj_dropout=0.3"
    "optimizer.parameters.lr=${LR}"
  )

  if [[ "${domain}" == "hypergraph" ]]; then
    override_array+=("model.backbone.hidden_dim=${HIDDEN}")
  fi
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
    *) HYDRA_OVERRIDES+=("${arg}") ;;
  esac
done

mkdir -p "${RESULTS_ROOT}/logs"
MANIFEST="${RESULTS_ROOT}/manifest.tsv"
printf "domain\tlifting\tmodel_label\tdataset\tmodel_config\ttransform\tdepth\tseed\tgpu\tstatus\tlog\n" > "${MANIFEST}"

cd "${PROJECT_ROOT}" || exit 1

run_one() {
  local domain="$1" lifting="$2" dataset="$3" depth="$4" seed="$5" gpu_id="$6"
  local model_config transform depth_key model_label dataset_name domain_name lifting_name results_model_name log_file

  model_config="$(domain_model "${domain}")" || return 2
  transform="$(lifting_transform "${domain}" "${lifting}")" || return 2
  depth_key="$(domain_depth_key "${domain}")" || return 2
  model_label="$(domain_label "${domain}")"
  dataset_name="$(safe_name "${dataset}")"
  domain_name="$(safe_name "${domain}")"
  lifting_name="$(safe_name "${lifting}")"
  results_model_name="$(echo "${model_label}_${lifting}_D${depth}" | tr '() -' '____')"
  log_file="${RESULTS_ROOT}/logs/${domain_name}_${lifting_name}_${dataset_name}_depth${depth}_seed${seed}.log"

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
    "hydra.run.dir=${RESULTS_ROOT}/${domain_name}/${lifting_name}/${dataset_name}/depth_${depth}/seed_${seed}"
    "hydra.sweep.dir=${RESULTS_ROOT}/${domain_name}/${lifting_name}/${dataset_name}/depth_${depth}/multiruns"
  )

  if [[ "${transform}" != "auto" ]]; then
    cmd+=("transforms=${transform}")
  fi
  append_common_overrides cmd "${domain}"
  if [[ "${FAST_DEV_RUN}" -eq 1 ]]; then
    cmd+=("+trainer.fast_dev_run=true")
  fi
  if [[ "${#HYDRA_OVERRIDES[@]}" -gt 0 ]]; then
    cmd+=("${HYDRA_OVERRIDES[@]}")
  fi

  echo "RUN domain=${domain} lifting=${lifting} dataset=${dataset} depth=${depth} seed=${seed} gpu=${gpu_id}"
  if [[ "${DRY_RUN}" -eq 1 ]]; then
    printf 'CUDA_VISIBLE_DEVICES=%q ' "${gpu_id}"
    printf '%q ' "${cmd[@]}"
    printf '\n'
    printf "%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\tdry-run\t%s\n" \
      "${domain}" "${lifting}" "${model_label}" "${dataset}" "${model_config}" "${transform}" "${depth}" "${seed}" "${gpu_id}" "${log_file}" >> "${MANIFEST}"
    return 0
  fi

  local status
  if CUDA_VISIBLE_DEVICES="${gpu_id}" "${cmd[@]}" > "${log_file}" 2>&1; then
    status=complete
  else
    status=failed
  fi
  printf "%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n" \
    "${domain}" "${lifting}" "${model_label}" "${dataset}" "${model_config}" "${transform}" "${depth}" "${seed}" "${gpu_id}" "${status}" "${log_file}" >> "${MANIFEST}"
}

echo "PROJECT_ROOT=${PROJECT_ROOT}"
echo "RESULTS_ROOT=${RESULTS_ROOT}"
echo "DOMAINS=${DOMAINS}"
echo "DATASETS=${DATASETS}"
echo "DEPTHS=${DEPTHS} SEEDS=${SEEDS}"
echo "GRAPH_LIFTINGS=${GRAPH_LIFTINGS}"
echo "HYPERGRAPH_LIFTINGS=${HYPERGRAPH_LIFTINGS}"
echo "SIMPLICIAL_LIFTINGS=${SIMPLICIAL_LIFTINGS}"
echo "CELL_LIFTINGS=${CELL_LIFTINGS}"
echo "HIDDEN=${HIDDEN} LR=${LR} BATCH_SIZE=${BATCH_SIZE}"
echo "CUDA_DEVICES=${CUDA_DEVICES_NORMALIZED} MAX_PARALLEL=${MAX_PARALLEL}"

job_index=0
for domain in ${DOMAINS}; do
  liftings="$(domain_liftings "${domain}")" || exit 2
  for lifting in ${liftings}; do
    for dataset in ${DATASETS}; do
      for depth in ${DEPTHS}; do
        for seed in ${SEEDS}; do
          gpu_id="$(gpu_for_job "${job_index}")"
          job_index=$((job_index + 1))
          if [[ "${DRY_RUN}" -eq 1 || "${MAX_PARALLEL}" -eq 1 ]]; then
            run_one "${domain}" "${lifting}" "${dataset}" "${depth}" "${seed}" "${gpu_id}"
          else
            wait_for_slot
            run_one "${domain}" "${lifting}" "${dataset}" "${depth}" "${seed}" "${gpu_id}" &
          fi
        done
      done
    done
  done
done

wait
echo "Finished. Manifest: ${MANIFEST}"
