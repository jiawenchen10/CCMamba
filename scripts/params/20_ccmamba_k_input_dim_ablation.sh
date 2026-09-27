

set -u
set -o pipefail


CUDA_DEVICE="${CUDA_DEVICE:-0}"
CUDA_DEVICES="${CUDA_DEVICES:-${CUDA_DEVICE}}"
MAX_PARALLEL="${MAX_PARALLEL:-1}"

DATASETS="${DATASETS:-graph/MUTAG graph/PROTEINS graph/IMDB-BINARY graph/roman_empire graph/cocitation_cora graph/cocitation_citeseer}"
DEPTHS="${DEPTHS:-2}"
SEEDS="${SEEDS:-0 3 5 7 9}"
DIM_VARIANTS="${DIM_VARIANTS:-rank0 rank01 rank012}"

HIDDEN="${HIDDEN:-128}"
BATCH_SIZE="${BATCH_SIZE:-1}"
LR="${LR:-0.0005}"
MAX_EPOCHS="${MAX_EPOCHS:-500}"
MIN_EPOCHS="${MIN_EPOCHS:-50}"
CHECK_VAL_EVERY="${CHECK_VAL_EVERY:-5}"
PATIENCE="${PATIENCE:-10}"
RESULTS_ROOT="${RESULTS_ROOT:-${PROJECT_ROOT}/results/20_ccmamba_k_input_dim_ablation}"

export WANDB_MODE="${WANDB_MODE:-disabled}"
export PROJECT_ROOT
export PYTHONPATH="${PROJECT_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

CUDA_DEVICES_NORMALIZED="${CUDA_DEVICES//,/ }"
read -r -a GPU_IDS <<< "${CUDA_DEVICES_NORMALIZED}"
if [[ "${#GPU_IDS[@]}" -eq 0 ]]; then
  echo "CUDA_DEVICES is empty; set CUDA_DEVICES='0 1 2 3' or CUDA_DEVICE=0" >&2
  exit 2
fi

if ! [[ "${MAX_PARALLEL}" =~ ^[0-9]+$ ]] || [[ "${MAX_PARALLEL}" -lt 1 ]]; then
  echo "MAX_PARALLEL must be a positive integer, got: ${MAX_PARALLEL}" >&2
  exit 2
fi

safe_name() {
  echo "$1" | tr '/:' '__'
}

gpu_for_job() {
  local job_index="$1"
  echo "${GPU_IDS[$((job_index % ${#GPU_IDS[@]}))]}"
}

variant_dimensions() {
  case "$1" in
    rank0) echo "[0]" ;;
    rank01) echo "[0,1]" ;;
    rank012) echo "[0,1,2]" ;;
    *) echo ""; return 1 ;;
  esac
}

variant_model() {
  case "$1" in
    rank0) echo "${RANK0_MODEL_CONFIG:-graph/gmamba_k}" ;;
    rank01) echo "${RANK01_MODEL_CONFIG:-hypergraph/hypergraphmamba_k}" ;;
    rank012) echo "${RANK012_MODEL_CONFIG:-combinatorial/ccmamba_k}" ;;
    *) echo ""; return 1 ;;
  esac
}

variant_transform() {
  local variant="$1"
  local dataset="$2"

  case "${variant}" in
    rank0)
      echo "${RANK0_TRANSFORM:-auto}"
      ;;
    rank01)
      case "${dataset}" in
        graph/IMDB-BINARY|graph/IMDB-MULTI)
          echo "${RANK01_TRANSFORM_IMDB:-liftings/graph2hypergraph_default_with_degree_features}"
          ;;
        *)
          echo "${RANK01_TRANSFORM:-liftings/graph2hypergraph_default}"
          ;;
      esac
      ;;
    rank012)
      echo "${RANK012_TRANSFORM:-exp_combinatorial/g2cc_graph_triangle_induced_cc}"
      ;;
    *)
      echo ""
      return 1
      ;;
  esac
}

variant_depth_key() {
  case "$1" in
    rank0) echo "${RANK0_DEPTH_KEY:-model.backbone.num_layers}" ;;
    rank01) echo "${RANK01_DEPTH_KEY:-model.backbone.n_layers}" ;;
    rank012) echo "${RANK012_DEPTH_KEY:-model.backbone.layers}" ;;
    *) echo ""; return 1 ;;
  esac
}

variant_label() {
  case "$1" in
    rank0) echo "rank0" ;;
    rank01) echo "rank0_rank1" ;;
    rank012) echo "rank0_rank1_rank2" ;;
    *) echo "$1" ;;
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
    *) HYDRA_OVERRIDES+=("${arg}") ;;
  esac
done

mkdir -p "${RESULTS_ROOT}/logs"
MANIFEST="${RESULTS_ROOT}/manifest.tsv"
printf "variant\tselected_dimensions\tdataset\tmodel_config\ttransform\tdepth\tseed\tgpu\tstatus\tlog\n" > "${MANIFEST}"

cd "${PROJECT_ROOT}" || exit 1

run_one() {
  local variant="$1" dataset="$2" depth="$3" seed="$4" gpu_id="$5"
  local dims model_config transform depth_key variant_name dataset_name results_model_name log_file

  dims="$(variant_dimensions "${variant}")" || return 2
  model_config="$(variant_model "${variant}")" || return 2
  transform="$(variant_transform "${variant}" "${dataset}")" || return 2
  depth_key="$(variant_depth_key "${variant}")" || return 2
  variant_name="$(variant_label "${variant}")"
  dataset_name="$(safe_name "${dataset}")"
  results_model_name="CCMamba-K-${variant_name}"
  log_file="${RESULTS_ROOT}/logs/${variant_name}_${dataset_name}_depth${depth}_seed${seed}.log"

  local cmd=(
    "${PYTHON_BIN}" -m topobench
    "model=${model_config}"
    "dataset=${dataset}"
    "seed=${seed}"
    "dataset.split_params.data_seed=${seed}"
    "dataset.dataloader_params.batch_size=${BATCH_SIZE}"
    "model.feature_encoder.out_channels=${HIDDEN}"
    "model.feature_encoder.proj_dropout=0.3"
    "${depth_key}=${depth}"
    "optimizer.parameters.lr=${LR}"
    "++model.results_model_name=${results_model_name}"
    "trainer.max_epochs=${MAX_EPOCHS}"
    "trainer.min_epochs=${MIN_EPOCHS}"
    "trainer.check_val_every_n_epoch=${CHECK_VAL_EVERY}"
    "callbacks.early_stopping.patience=${PATIENCE}"
    "logger=csv"
    "hydra.run.dir=${RESULTS_ROOT}/${variant_name}/${dataset_name}/depth_${depth}/seed_${seed}"
    "hydra.sweep.dir=${RESULTS_ROOT}/${variant_name}/${dataset_name}/depth_${depth}/multiruns"
  )

  if [[ "${transform}" != "auto" ]]; then
    cmd+=("transforms=${transform}")
  fi

  if [[ "${FAST_DEV_RUN}" -eq 1 ]]; then
    cmd+=("+trainer.fast_dev_run=true")
  fi
  if [[ "${#HYDRA_OVERRIDES[@]}" -gt 0 ]]; then
    cmd+=("${HYDRA_OVERRIDES[@]}")
  fi

  echo "RUN variant=${variant_name} dims=${dims} model=${model_config} transform=${transform} dataset=${dataset} depth=${depth} seed=${seed} gpu=${gpu_id}"
  if [[ "${DRY_RUN}" -eq 1 ]]; then
    printf 'CUDA_VISIBLE_DEVICES=%q ' "${gpu_id}"
    printf '%q ' "${cmd[@]}"
    printf '\n'
    printf "%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\tdry-run\t%s\n" \
      "${variant_name}" "${dims}" "${dataset}" "${model_config}" "${transform}" "${depth}" "${seed}" "${gpu_id}" "${log_file}" >> "${MANIFEST}"
    return 0
  fi

  local status
  if CUDA_VISIBLE_DEVICES="${gpu_id}" "${cmd[@]}" > "${log_file}" 2>&1; then
    status=complete
  else
    status=failed
  fi
  printf "%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n" \
    "${variant_name}" "${dims}" "${dataset}" "${model_config}" "${transform}" "${depth}" "${seed}" "${gpu_id}" "${status}" "${log_file}" >> "${MANIFEST}"
}

echo "PROJECT_ROOT=${PROJECT_ROOT}"
echo "RESULTS_ROOT=${RESULTS_ROOT}"
echo "RANK0_MODEL=${RANK0_MODEL_CONFIG:-graph/gmamba_k} TRANSFORM=${RANK0_TRANSFORM:-auto}"
echo "RANK01_MODEL=${RANK01_MODEL_CONFIG:-hypergraph/hypergraphmamba_k} TRANSFORM=${RANK01_TRANSFORM:-liftings/graph2hypergraph_default}"
echo "RANK012_MODEL=${RANK012_MODEL_CONFIG:-combinatorial/ccmamba_k} TRANSFORM=${RANK012_TRANSFORM:-exp_combinatorial/g2cc_graph_triangle_induced_cc}"
echo "DATASETS=${DATASETS}"
echo "DIM_VARIANTS=${DIM_VARIANTS}"
echo "DEPTHS=${DEPTHS} SEEDS=${SEEDS}"
echo "HIDDEN=${HIDDEN} LR=${LR} BATCH_SIZE=${BATCH_SIZE}"
echo "CUDA_DEVICES=${CUDA_DEVICES_NORMALIZED} MAX_PARALLEL=${MAX_PARALLEL}"

job_index=0
for variant in ${DIM_VARIANTS}; do
  variant_dimensions "${variant}" >/dev/null || {
    echo "Unknown DIM_VARIANT=${variant}; expected rank0 rank01 rank012" >&2
    exit 2
  }
  for dataset in ${DATASETS}; do
    for depth in ${DEPTHS}; do
      for seed in ${SEEDS}; do
        gpu_id="$(gpu_for_job "${job_index}")"
        job_index=$((job_index + 1))
        if [[ "${DRY_RUN}" -eq 1 || "${MAX_PARALLEL}" -eq 1 ]]; then
          run_one "${variant}" "${dataset}" "${depth}" "${seed}" "${gpu_id}"
        else
          wait_for_slot
          run_one "${variant}" "${dataset}" "${depth}" "${seed}" "${gpu_id}" &
        fi
      done
    done
  done
done

wait
echo "Finished. Manifest: ${MANIFEST}"
