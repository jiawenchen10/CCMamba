
set -u
set -o pipefail

CUDA_DEVICE="${CUDA_DEVICE:-0}"
CUDA_DEVICES="${CUDA_DEVICES:-${CUDA_DEVICE}}"
MAX_PARALLEL="${MAX_PARALLEL:-1}"

DOMAINS="${DOMAINS:-simplicial}" # hypergraph simplicial cell

DATASETS="${DATASETS:-graph/MUTAG graph/PROTEINS graph/IMDB-BINARY graph/IMDB-MULTI graph/roman_empire graph/amazon_ratings graph/minesweeper graph/cocitation_cora graph/cocitation_citeseer graph/cocitation_pubmed}"

# DATASETS="${DATASETS:-graph/MUTAG graph/PROTEINS graph/IMDB-BINARY graph/IMDB-MULTI graph/NCI1 graph/NCI109}"
DEPTHS="${DEPTHS:-2}"
SEEDS="${SEEDS:-0 3 5 7 9}"

HYPERGRAPH_LIFTINGS="${HYPERGRAPH_LIFTINGS:-forman_ricci_curvature modularity_maximization mapper}"
SIMPLICIAL_LIFTINGS="${SIMPLICIAL_LIFTINGS:-neighborhood_complex}" # eccentricity latent_clique vietoris_rips clique khop graph_induced line dnd
CELL_LIFTINGS="${CELL_LIFTINGS:-cycle discrete_configuration_complex}"

HIDDEN="${HIDDEN:-128}"
BATCH_SIZE_OVERRIDE="${BATCH_SIZE:-}"
LR="${LR:-0.005}"
MAX_EPOCHS="${MAX_EPOCHS:-500}"
MIN_EPOCHS="${MIN_EPOCHS:-50}"
CHECK_VAL_EVERY="${CHECK_VAL_EVERY:-5}"
PATIENCE="${PATIENCE:-10}"
RESULTS_ROOT="${RESULTS_ROOT:-${PROJECT_ROOT}/results/19_ccmamba_k_improv_ablation}"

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

dataset_batch_size() {
  local dataset="$1"

  if [[ -n "${BATCH_SIZE_OVERRIDE}" ]]; then
    echo "${BATCH_SIZE_OVERRIDE}"
    return 0
  fi

  case "${dataset}" in
    graph/MUTAG|MUTAG|graph/PROTEINS|PROTEINS)
      echo 128
      ;;
    graph/IMDB-BINARY|IMDB-BINARY|graph/IMDB-MULTI|IMDB-MULTI)
      echo 256
      ;;
    *)
      echo 1
      ;;
  esac
}

domain_model() {
  case "$1" in
    hypergraph) echo "hypergraph/hypergraphmamba_k" ;;
    simplicial|simplex) echo "simplicial/smamba_k" ;;
    cell|cellular) echo "cell/ccmamba_k" ;;
    *) echo ""; return 1 ;;
  esac
}

domain_label() {
  case "$1" in
    hypergraph) echo "CCMamba-K(hypergraph)" ;;
    simplicial|simplex) echo "CCMamba-K(simplex)" ;;
    cell|cellular) echo "CCMamba-K(cellular)" ;;
    *) echo "CCMamba-K($1)" ;;
  esac
}

domain_depth_key() {
  case "$1" in
    hypergraph|simplicial|simplex|cell|cellular) echo "model.backbone.n_layers" ;;
    *) echo ""; return 1 ;;
  esac
}

domain_liftings() {
  case "$1" in
    hypergraph) echo "${HYPERGRAPH_LIFTINGS}" ;;
    simplicial|simplex) echo "${SIMPLICIAL_LIFTINGS}" ;;
    cell|cellular) echo "${CELL_LIFTINGS}" ;;
    *) echo ""; return 1 ;;
  esac
}

lifting_transform() {
  local domain="$1"
  local lifting="$2"

  case "${domain}:${lifting}" in
    hypergraph:*) echo "exp_hypergraph/g2h_${lifting}" ;;
    simplicial:neighborhood_complex|simplex:neighborhood_complex) echo "exp_simplicial/g2h_neighborhood_complex" ;;
    simplicial:*|simplex:*) echo "exp_simplicial/g2s_${lifting}" ;;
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
  local model_config transform depth_key model_label dataset_name domain_name lifting_name results_model_name log_file batch_size

  model_config="$(domain_model "${domain}")" || return 2
  transform="$(lifting_transform "${domain}" "${lifting}")" || return 2
  depth_key="$(domain_depth_key "${domain}")" || return 2
  batch_size="$(dataset_batch_size "${dataset}")"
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
    "dataset.dataloader_params.batch_size=${batch_size}"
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

  echo "RUN domain=${domain} lifting=${lifting} dataset=${dataset} depth=${depth} seed=${seed} batch_size=${batch_size} gpu=${gpu_id}"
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
echo "HYPERGRAPH_LIFTINGS=${HYPERGRAPH_LIFTINGS}"
echo "SIMPLICIAL_LIFTINGS=${SIMPLICIAL_LIFTINGS}"
echo "CELL_LIFTINGS=${CELL_LIFTINGS}"
if [[ -n "${BATCH_SIZE_OVERRIDE}" ]]; then
  echo "HIDDEN=${HIDDEN} LR=${LR} BATCH_SIZE_OVERRIDE=${BATCH_SIZE_OVERRIDE}"
else
  echo "HIDDEN=${HIDDEN} LR=${LR} BATCH_SIZE=auto(MUTAG/PROTEINS=128, IMDB=256, others=1)"
fi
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
