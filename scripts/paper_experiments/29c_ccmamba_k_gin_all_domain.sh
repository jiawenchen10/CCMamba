#!/usr/bin/env bash
# ============================================================================
# CCMamba*-K(GIN/input graph) add-on for graph-domain benchmarks.
#
# Runs CCMamba-K variants on the same graph-domain datasets as experiment 29,
# but dispatches them to four structural domains:
#   graph      -> graph/gin_gmamba_k             (GIN -> CCMamba-K on input graph)
#   hypergraph -> hypergraph/gin_hypergraphmamba_k (rank-wise GIN -> CCMamba-K)
#   simplicial -> simplicial/gin_smamba_k          (rank-wise GIN -> CCMamba-K)
#   cell       -> cell/gin_ccmamba_k               (rank-wise GIN -> CCMamba-K)
#
# This is intentionally separate from 29_brec_integrated_graph_domain.sh so that
# the new CCMamba*-K(GIN) rows can be generated and merged into the paper table
# without touching the baseline sweep.
#
# Example:
#   CUDA_DEVICES="0 1 2 3" MAX_PARALLEL=4 \
#   bash scripts/paper_experiments/29c_ccmamba_k_gin_all_domain.sh
#
# Quick syntax/command check:
#   bash scripts/paper_experiments/29c_ccmamba_k_gin_all_domain.sh --dry-run
# ============================================================================

set -u
set -o pipefail

LR_OVERRIDE="${LR-}"
MAX_EPOCHS_OVERRIDE="${MAX_EPOCHS-}"
DEPTHS_OVERRIDE="${DEPTHS-}"

PROJECT_ROOT="${PROJECT_ROOT:-/public/chenjiawen/HG/TopoBench}"
PYTHON_BIN="${PYTHON_BIN:-/home/chenjiawen/miniconda3/envs/eqmb/bin/python}"
CUDA_DEVICE="${CUDA_DEVICE:-0}"
CUDA_DEVICES="${CUDA_DEVICES:-${CUDA_DEVICE}}"
MAX_PARALLEL="${MAX_PARALLEL:-1}"

DOMAINS="${DOMAINS:-graph hypergraph simplicial cell}"
DATASETS="${DATASETS:-graph/MUTAG graph/PROTEINS graph/IMDB-BINARY graph/IMDB-MULTI graph/roman_empire graph/amazon_ratings graph/minesweeper graph/cocitation_cora graph/cocitation_citeseer graph/cocitation_pubmed}"
SEEDS="${SEEDS:-0 3 5 7 9}"
DEPTHS="${DEPTHS:-2}"

# Conservative defaults; dataset-specific overrides below match the 29 graph-domain setup.
HIDDEN="${HIDDEN:-64}"
BATCH_SIZE="${BATCH_SIZE:-1}"
LR="${LR:-0.005}"
D_STATE="${D_STATE:-16}"
EXPAND="${EXPAND:-2}"
DROPOUT="${DROPOUT:-0.1}"
GIN_LAYERS="${GIN_LAYERS:-1}"
GIN_DROPOUT="${GIN_DROPOUT:-0.0}"
GIN_RANKS="${GIN_RANKS:-auto}"
GIN_RANKS_SET="${GIN_RANKS_SET:-${GIN_RANKS}}"
MAX_EPOCHS="${MAX_EPOCHS:-1000}"
MIN_EPOCHS="${MIN_EPOCHS:-30}"
CHECK_VAL_EVERY="${CHECK_VAL_EVERY:-5}"
PATIENCE="${PATIENCE:-10}"
MAX_CELL_LENGTH="${MAX_CELL_LENGTH:-10}"
RESULTS_ROOT="${RESULTS_ROOT:-${PROJECT_ROOT}/results/29c_ccmamba_k_gin_gated/$(date +%Y%m%d_%H%M%S)_$$}"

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

domain_model() {
  case "$1" in
    graph) echo "graph/gin_gmamba_k" ;;
    hypergraph) echo "hypergraph/gin_hypergraphmamba_k" ;;
    simplicial|simplex) echo "simplicial/gin_smamba_k" ;;
    cell|cellular) echo "cell/gin_ccmamba_k" ;;
    *) echo ""; return 1 ;;
  esac
}

domain_label() {
  case "$1" in
    graph) echo "CCMamba-K-GIN-Graph" ;;
    hypergraph) echo "CCMamba-K-GIN-Hypergraph" ;;
    simplicial|simplex) echo "CCMamba-K-GIN-Simplex" ;;
    cell|cellular) echo "CCMamba-K-GIN-Cellular" ;;
    *) echo "CCMamba-K-$1" ;;
  esac
}

resolve_gin_ranks() {
  local domain="$1" ranks="$2"
  if [[ "${ranks}" != "auto" ]]; then
    echo "${ranks}"
    return 0
  fi
  case "${domain}" in
    graph) echo "input" ;;
    hypergraph|cell|cellular) echo "01" ;;
    simplicial|simplex) echo "02" ;;
    *) echo "${ranks}" ;;
  esac
}

domain_depth_key() {
  case "$1" in
    graph) echo "model.backbone.num_layers" ;;
    hypergraph|simplicial|simplex|cell|cellular) echo "model.backbone.n_layers" ;;
    *) echo ""; return 1 ;;
  esac
}

domain_transform() {
  local domain="$1" dataset="$2"
  case "${domain}:${dataset}" in
    graph:*) echo "no_transform" ;;
    hypergraph:graph/IMDB-BINARY|hypergraph:graph/IMDB-MULTI) echo "liftings/graph2hypergraph_default_with_degree_features" ;;
    hypergraph:*) echo "exp_hypergraph/g2h_khop" ;;
    simplicial:graph/IMDB-BINARY|simplicial:graph/IMDB-MULTI|simplex:graph/IMDB-BINARY|simplex:graph/IMDB-MULTI) echo "liftings/graph2simplicial_default_with_degree_features" ;;
    simplicial:*|simplex:*) echo "exp_simplicial/g2s_clique" ;;
    cell:graph/IMDB-BINARY|cell:graph/IMDB-MULTI|cellular:graph/IMDB-BINARY|cellular:graph/IMDB-MULTI) echo "exp_cell/g2c_cycle_with_degree_features" ;;
    cell:*|cellular:*) echo "exp_cell/g2c_cycle" ;;
    *) echo ""; return 1 ;;
  esac
}

set_dataset_hparams() {
  local dataset="$1"
  run_batch_size="${BATCH_SIZE}"
  run_lr="${LR}"
  run_hidden="${HIDDEN}"
  run_depth="${depth}"
  run_d_state="${D_STATE}"
  run_expand="${EXPAND}"
  run_dropout="${DROPOUT}"
  run_max_epochs="${MAX_EPOCHS}"
  run_max_cell_length="${MAX_CELL_LENGTH}"
  run_selected_dimensions=""

  case "${dataset}" in
    graph/amazon_ratings)
      run_batch_size="1"; run_lr="0.005"; run_hidden="128"; run_depth="3"; run_d_state="16"; run_expand="2"; run_dropout="0.25"; run_max_epochs="1000"; run_selected_dimensions="[0,1]" ;;
    graph/minesweeper)
      run_batch_size="1"; run_lr="0.01"; run_hidden="64"; run_depth="2"; run_d_state="16"; run_expand="2"; run_dropout="0.25"; run_max_epochs="1000"; run_selected_dimensions="[0,1,2]" ;;
    graph/roman_empire)
      run_batch_size="1"; run_lr="0.01"; run_hidden="64"; run_depth="2"; run_d_state="16"; run_expand="2"; run_dropout="0.5"; run_max_epochs="1000"; run_selected_dimensions="[0,1,2]" ;;
    graph/cocitation_cora)
      run_batch_size="1"; run_lr="0.005"; run_hidden="128"; run_depth="2"; run_d_state="16"; run_expand="2"; run_dropout="0.5"; run_max_epochs="1000"; run_selected_dimensions="[0,1,2]" ;;
    graph/cocitation_citeseer)
      run_batch_size="1"; run_lr="0.005"; run_hidden="128"; run_depth="2"; run_d_state="16"; run_expand="2"; run_dropout="0.25"; run_max_epochs="1000"; run_selected_dimensions="[0,1,2]" ;;
    graph/cocitation_pubmed)
      run_batch_size="1"; run_lr="0.005"; run_hidden="64"; run_depth="2"; run_d_state="16"; run_expand="2"; run_dropout="0.5"; run_max_epochs="1000"; run_selected_dimensions="[0,1,2]" ;;
  esac
  if [[ -n "${LR_OVERRIDE}" ]]; then run_lr="${LR_OVERRIDE}"; fi
  if [[ -n "${MAX_EPOCHS_OVERRIDE}" ]]; then run_max_epochs="${MAX_EPOCHS_OVERRIDE}"; fi
  if [[ -n "${DEPTHS_OVERRIDE}" ]]; then run_depth="${depth}"; fi
}

append_model_overrides() {
  local -n cmd_ref="$1"
  local domain="$2"
  local gin_ranks="$3"

  cmd_ref+=(
    "model.feature_encoder.out_channels=${run_hidden}"
    "model.feature_encoder.proj_dropout=${run_dropout}"
    "optimizer.parameters.lr=${run_lr}"
  )

  case "${domain}" in
    graph)
      cmd_ref+=(
        "model.backbone.d_state=${run_d_state}"
        "model.backbone.expand=${run_expand}"
        "model.backbone.dropout=${run_dropout}"
        "model.backbone.gin_dropout=${GIN_DROPOUT}"
        "model.backbone.gin_layers=${GIN_LAYERS}"
      )
      ;;
    hypergraph)
      cmd_ref+=(
        "model.backbone.hidden_dim=${run_hidden}"
        "model.backbone.d_state=${run_d_state}"
        "model.backbone.expand=${run_expand}"
        "model.backbone.dropout=${run_dropout}"
        "model.backbone.gin_dropout=${GIN_DROPOUT}"
        "model.backbone.gin_layers=${GIN_LAYERS}"
        "model.backbone.gin_ranks='${gin_ranks}'"
      )
      ;;
    simplicial|simplex)
      cmd_ref+=(
        "model.backbone.d_state=${run_d_state}"
        "model.backbone.expand=${run_expand}"
        "model.backbone.dropout=${run_dropout}"
        "model.backbone.gin_dropout=${GIN_DROPOUT}"
        "model.backbone.gin_layers=${GIN_LAYERS}"
        "model.backbone.gin_ranks='${gin_ranks}'"
      )
      ;;
    cell|cellular)
      cmd_ref+=(
        "model.backbone.d_state=${run_d_state}"
        "model.backbone.expand=${run_expand}"
        "model.backbone.dropout=${run_dropout}"
        "model.backbone.gin_dropout=${GIN_DROPOUT}"
        "model.backbone.gin_layers=${GIN_LAYERS}"
        "model.backbone.gin_ranks='${gin_ranks}'"
      )
      ;;
  esac

  # Native graph and the default hypergraph lifting should use their config defaults.
  # Simplicial/cellular liftings may expose rank 2, so dataset-specific ranks apply there.
  if [[ "${domain}" == "simplicial" || "${domain}" == "simplex" || "${domain}" == "cell" || "${domain}" == "cellular" ]]; then
    if [[ -n "${run_selected_dimensions}" ]]; then
      cmd_ref+=("++model.feature_encoder.selected_dimensions=${run_selected_dimensions}")
    fi
  fi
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

# Reject unsupported experiments before creating files or launching any jobs.
for domain in ${DOMAINS}; do
  for rank_spec in ${GIN_RANKS_SET}; do
    resolved="$(resolve_gin_ranks "${domain}" "${rank_spec}")"
    case "${domain}" in
      graph) ;;
      hypergraph|cell|cellular)
        if [[ ! "${resolved}" =~ ^[01]+$ ]]; then
          echo "Unsupported gin_ranks=${resolved} for ${domain}; use 0, 1, or 01." >&2
          exit 2
        fi ;;
      simplicial|simplex)
        if [[ ! "${resolved}" =~ ^[012]+$ ]]; then
          echo "Unsupported gin_ranks=${resolved} for ${domain}." >&2
          exit 2
        fi ;;
      *) echo "Unsupported domain: ${domain}" >&2; exit 2 ;;
    esac
  done
done

mkdir -p "${RESULTS_ROOT}/logs"
MANIFEST="${RESULTS_ROOT}/manifest.tsv"
printf "domain\tdataset\tmodel_label\tmodel_config\ttransform\tgin_ranks\tdepth\tseed\tgpu\tstatus\tlog\n" > "${MANIFEST}"

cd "${PROJECT_ROOT}" || exit 1

run_one() {
  local domain="$1" dataset="$2" depth="$3" seed="$4" gpu_id="$5" gin_rank_spec="$6"
  local model_config transform depth_key model_label dataset_name domain_name log_file gin_ranks gin_suffix

  set_dataset_hparams "${dataset}"
  model_config="$(domain_model "${domain}")" || return 2
  transform="$(domain_transform "${domain}" "${dataset}")" || return 2
  depth_key="$(domain_depth_key "${domain}")" || return 2
  gin_ranks="$(resolve_gin_ranks "${domain}" "${gin_rank_spec}")"
  gin_suffix="$(safe_name "${gin_ranks}")"
  model_label="$(domain_label "${domain}")"
  if [[ "${domain}" != "graph" ]]; then
    model_label="${model_label}-r${gin_ranks}"
  fi
  dataset_name="$(safe_name "${dataset}")"
  domain_name="$(safe_name "${domain}")"
  log_file="${RESULTS_ROOT}/logs/${domain_name}_${dataset_name}_gin${gin_suffix}_depth${run_depth}_seed${seed}.log"

  local cmd=(
    "${PYTHON_BIN}" -m topobench
    "model=${model_config}"
    "dataset=${dataset}"
    "seed=${seed}"
    "dataset.split_params.data_seed=${seed}"
    "dataset.dataloader_params.batch_size=${run_batch_size}"
    "${depth_key}=${run_depth}"
    "++model.results_model_name=${model_label}"
    "trainer.max_epochs=${run_max_epochs}"
    "trainer.min_epochs=${MIN_EPOCHS}"
    "trainer.check_val_every_n_epoch=${CHECK_VAL_EVERY}"
    "callbacks.early_stopping.patience=${PATIENCE}"
    "logger=csv"
    "hydra.run.dir=${RESULTS_ROOT}/${domain_name}/${dataset_name}/gin_${gin_suffix}/depth_${run_depth}/seed_${seed}"
    "hydra.sweep.dir=${RESULTS_ROOT}/${domain_name}/${dataset_name}/gin_${gin_suffix}/depth_${run_depth}/multiruns"
  )

  if [[ "${transform}" != "no_transform" ]]; then
    cmd+=("transforms=${transform}")
  fi

  append_model_overrides cmd "${domain}" "${gin_ranks}"

  if [[ "${FAST_DEV_RUN}" -eq 1 ]]; then
    cmd+=("+trainer.fast_dev_run=true")
  fi
  if [[ "${#HYDRA_OVERRIDES[@]}" -gt 0 ]]; then
    cmd+=("${HYDRA_OVERRIDES[@]}")
  fi

  echo "RUN domain=${domain} dataset=${dataset} model=${model_label} transform=${transform} depth=${run_depth} seed=${seed} gpu=${gpu_id}"
  if [[ "${DRY_RUN}" -eq 1 ]]; then
    printf 'CUDA_VISIBLE_DEVICES=%q ' "${gpu_id}"
    printf '%q ' "${cmd[@]}"
    printf '\n'
    printf "%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\tdry-run\t%s\n" \
      "${domain}" "${dataset}" "${model_label}" "${model_config}" "${transform}" "${gin_ranks}" "${run_depth}" "${seed}" "${gpu_id}" "${log_file}" >> "${MANIFEST}"
    return 0
  fi

  local status
  if CUDA_VISIBLE_DEVICES="${gpu_id}" "${cmd[@]}" > "${log_file}" 2>&1; then
    status=complete
  else
    status=failed
  fi
  printf "%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n" \
    "${domain}" "${dataset}" "${model_label}" "${model_config}" "${transform}" "${gin_ranks}" "${run_depth}" "${seed}" "${gpu_id}" "${status}" "${log_file}" >> "${MANIFEST}"
}

echo "PROJECT_ROOT=${PROJECT_ROOT}"
echo "RESULTS_ROOT=${RESULTS_ROOT}"
echo "DOMAINS=${DOMAINS}"
echo "DATASETS=${DATASETS}"
echo "DEPTHS=${DEPTHS} SEEDS=${SEEDS}"
echo "HIDDEN=${HIDDEN} LR=${LR} BATCH_SIZE=${BATCH_SIZE} MAX_EPOCHS=${MAX_EPOCHS}"
echo "GIN_LAYERS=${GIN_LAYERS} GIN_RANKS_SET=${GIN_RANKS_SET} GIN_DROPOUT=${GIN_DROPOUT}"
echo "CUDA_DEVICES=${CUDA_DEVICES_NORMALIZED} MAX_PARALLEL=${MAX_PARALLEL}"

job_index=0
for domain in ${DOMAINS}; do
  for dataset in ${DATASETS}; do
    for depth in ${DEPTHS}; do
      for seed in ${SEEDS}; do
        for gin_rank_spec in ${GIN_RANKS_SET}; do
          if [[ "${domain}" == "graph" && "${gin_rank_spec}" != "${GIN_RANKS_SET%% *}" ]]; then
            continue
          fi
          gpu_id="$(gpu_for_job "${job_index}")"
          job_index=$((job_index + 1))
          if [[ "${MAX_PARALLEL}" -le 1 || "${DRY_RUN}" -eq 1 ]]; then
            run_one "${domain}" "${dataset}" "${depth}" "${seed}" "${gpu_id}" "${gin_rank_spec}"
          else
            wait_for_slot
            run_one "${domain}" "${dataset}" "${depth}" "${seed}" "${gpu_id}" "${gin_rank_spec}" &
          fi
        done
      done
    done
  done
done

wait

echo "Finished. Manifest: ${MANIFEST}"
