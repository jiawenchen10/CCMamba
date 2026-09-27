#!/usr/bin/env bash
# Eq. (8) / phi_2 Combiner ablation for CCMamba-K.
# The sweep compares unnormalized sum (default) with mean, max, and attention.
#
# Results are written to named directories, not Hydra's numeric multirun
# directories:
#   <RESULTS_DIR>/<domain>/<dataset-label>/fusion_<mode>/seed_<seed>/

set -euo pipefail


RESULTS_DIR="${RESULTS_DIR:-${PROJECT_ROOT}/results/phi2_combiner_ablation}"
CUDA_DEVICE="${CUDA_DEVICE:-0}"
CUDA_DEVICES="${CUDA_DEVICES:-${CUDA_DEVICE}}"
MAX_PARALLEL="${MAX_PARALLEL:-1}"
DOMAINS="${DOMAINS:-graph hypergraph simplex cellular}"
FUSIONS="${FUSIONS:-sum mean max attention}"
SEEDS="${SEEDS:-0,3,5,7,9}"
DEPTH="${DEPTH:-2}"
HIDDEN="${HIDDEN:-128}"
BATCH_SIZE="${BATCH_SIZE:-1}"
LR="${LR:-0.0005}"
MAX_EPOCHS="${MAX_EPOCHS:-1000}"
MIN_EPOCHS="${MIN_EPOCHS:-50}"
CHECK_VAL_EVERY="${CHECK_VAL_EVERY:-1}"
PATIENCE="${PATIENCE:-50}"
METRIC_NAME="${METRIC_NAME:-test/accuracy}"

export WANDB_MODE="${WANDB_MODE:-disabled}"
export PROJECT_ROOT

DRY_RUN=0
for arg in "$@"; do
  case "${arg}" in
    --dry-run) DRY_RUN=1 ;;
  esac
done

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

if [[ "${MAX_PARALLEL}" -gt "${#GPU_IDS[@]}" ]]; then
  echo "WARN: MAX_PARALLEL=${MAX_PARALLEL} > number of CUDA_DEVICES=${#GPU_IDS[@]}; capping MAX_PARALLEL to ${#GPU_IDS[@]} to avoid oversubscription." >&2
  MAX_PARALLEL="${#GPU_IDS[@]}"
fi

JOB_INDEX=0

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

# label:Hydra dataset config. Labels are used as output directory names.
GRAPH_DATASETS=(
  "MUTAG:graph/MUTAG"
  "PROTEINS:graph/PROTEINS"
  "IMDB-B:graph/IMDB-BINARY"
  "IMDB-M:graph/IMDB-MULTI"
  "ROMAN-E:graph/roman_empire"
  "Amazon:graph/amazon_ratings"
  "Minesweeper:graph/minesweeper"
  "Cora:graph/cocitation_cora"
  "Citeseer:graph/cocitation_citeseer"
  "PubMed:graph/cocitation_pubmed"
)

HYPERGRAPH_DATASETS=(
  "20News:hypergraph/allset_20newsW100"
  "Mushroom:hypergraph/allset_mushroom"
  "HG-Cora:hypergraph/cocitation_cora"
  "HG-Citeseer:hypergraph/cocitation_citeseer"
  "HG-PubMed:hypergraph/cocitation_pubmed"
  "Coauthor-Cora:hypergraph/coauthorship_cora"
  "Coauthor-DBLP:hypergraph/coauthorship_dblp"
)

SIMPLEX_DATASETS=(
  "MANTRA-Name:simplicial/mantra_name_subset"
  "MANTRA-Genus:simplicial/mantra_genus_subset"
  "Manifold40:simplicial/manifold40"
)

# There is currently no cell2combinatorial lifting config in this repository.
# Populate CELLULAR_DATASETS and CELLULAR_TRANSFORM after adding that transform.
CELLULAR_DATASETS=()

mkdir -p "${RESULTS_DIR}/logs"
MANIFEST="${RESULTS_DIR}/manifest.tsv"
printf "domain\tdataset_label\tdataset\tfusion\tseed\tmodel\ttransform\tdepth\thidden\tlr\tstatus\trun_dir\tlog\n" > "${MANIFEST}"

cd "${PROJECT_ROOT}" || exit 1

as_words() {
  echo "$1" | tr ',' ' '
}

safe_name() {
  echo "$1" | tr '/:' '__'
}

domain_transform() {
  case "$1" in
    graph) echo "exp_combinatorial/g2cc_graph_triangle_induced_cc" ;;
    hypergraph) echo "exp_combinatorial/h2c_universal_strict" ;;
    simplex|simplicial) echo "liftings/simplicial2combinatorial_default" ;;
    cellular|cell)
      if [[ -n "${CELLULAR_TRANSFORM:-}" ]]; then
        echo "${CELLULAR_TRANSFORM}"
      else
        echo ""
        return 1
      fi
      ;;
    *) echo ""; return 1 ;;
  esac
}

aggregate_named_runs() {
  local run_root="$1" out_csv="$2"
  "${PYTHON_BIN}" - "${run_root}" "${METRIC_NAME}" "${out_csv}" <<'PY'
import csv
import glob
import os
import statistics
import sys

run_root, metric_name, out_csv = sys.argv[1:4]
rows = []

for metrics_path in glob.glob(os.path.join(run_root, "fusion_*", "seed_*", "csv", "version_*", "metrics.csv")):
    seed_dir = os.path.dirname(os.path.dirname(os.path.dirname(metrics_path)))
    fusion_dir = os.path.dirname(seed_dir)
    fusion = os.path.basename(fusion_dir).removeprefix("fusion_")
    seed = os.path.basename(seed_dir).removeprefix("seed_")
    with open(metrics_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        value = None
        for row in reader:
            raw = row.get(metric_name, "")
            if raw not in ("", None):
                try:
                    value = float(raw)
                except ValueError:
                    pass
        if value is not None:
            rows.append({"fusion": fusion, "seed": seed, "value": value, "run_dir": seed_dir})

by_fusion = {}
for row in rows:
    by_fusion.setdefault(row["fusion"], []).append(row)

summary = []
for fusion, items in sorted(by_fusion.items()):
    values = [item["value"] for item in sorted(items, key=lambda item: item["seed"])]
    summary.append({
        "fusion": fusion,
        "n_seeds": len(values),
        "mean": statistics.mean(values),
        "std": statistics.pstdev(values) if len(values) > 1 else 0.0,
        "values": values,
    })

os.makedirs(os.path.dirname(out_csv), exist_ok=True)
with open(out_csv, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=["fusion", "n_seeds", "mean", "std", "values"])
    writer.writeheader()
    writer.writerows(summary)

print(f"Aggregated {len(rows)} runs into {out_csv}")
PY
}

run_one() {
  local domain="$1" label="$2" dataset="$3" transform="$4" fusion="$5" seed="$6" gpu_id="$7"
  local domain_name dataset_name run_root run_dir log_file status
  domain_name="$(safe_name "${domain}")"
  dataset_name="$(safe_name "${label}")"
  run_root="${RESULTS_DIR}/${domain_name}/${dataset_name}"
  run_dir="${run_root}/fusion_${fusion}/seed_${seed}"
  log_file="${RESULTS_DIR}/logs/${domain_name}_${dataset_name}_fusion_${fusion}_seed_${seed}.log"
  mkdir -p "${run_dir}" "$(dirname "${log_file}")"

  local cmd=(
    "${PYTHON_BIN}" -m topobench
    "model=combinatorial/ccmamba_k"
    "dataset=${dataset}"
    "transforms=${transform}"
    "seed=${seed}"
    "dataset.split_params.data_seed=${seed}"
    "dataset.dataloader_params.batch_size=${BATCH_SIZE}"
    "model.feature_encoder.out_channels=${HIDDEN}"
    "model.feature_encoder.proj_dropout=0.3"
    "model.backbone.layers=${DEPTH}"
    "model.backbone.route_fusion=${fusion}"
    "++model.results_model_name=CCMamba-K-${domain_name}-${dataset_name}-phi2-${fusion}"
    "optimizer.parameters.lr=${LR}"
    "trainer.accelerator=gpu"
    "trainer.devices=[0]"
    "trainer.max_epochs=${MAX_EPOCHS}"
    "trainer.min_epochs=${MIN_EPOCHS}"
    "trainer.check_val_every_n_epoch=${CHECK_VAL_EVERY}"
    "callbacks.early_stopping.patience=${PATIENCE}"
    "logger=csv"
    "hydra.run.dir=${run_dir}"
  )

  case "${dataset}" in
    simplicial/mantra_*) cmd+=("model.readout.readout_name=NoReadOut") ;;
    simplicial/manifold40) cmd+=("model.feature_encoder.in_channels=[6,4,10]") ;;
  esac

  echo "RUN domain=${domain_name} dataset=${label} fusion=${fusion} seed=${seed} gpu=${gpu_id}"
  if [[ "${DRY_RUN}" -eq 1 ]]; then
    printf 'CUDA_VISIBLE_DEVICES=%q ' "${gpu_id}"
    printf '%q ' "${cmd[@]}"
    printf '\n'
    printf "%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n" \
      "${domain_name}" "${label}" "${dataset}" "${fusion}" "${seed}" \
      "combinatorial/ccmamba_k" "${transform}" "${DEPTH}" "${HIDDEN}" "${LR}" \
      "dry-run" "${run_dir}" "${log_file}" >> "${MANIFEST}"
    return 0
  fi

  if CUDA_VISIBLE_DEVICES="${gpu_id}" "${cmd[@]}" > "${log_file}" 2>&1; then
    status="complete"
  else
    status="failed"
  fi
  printf "%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n" \
    "${domain_name}" "${label}" "${dataset}" "${fusion}" "${seed}" \
    "combinatorial/ccmamba_k" "${transform}" "${DEPTH}" "${HIDDEN}" "${LR}" \
    "${status}" "${run_dir}" "${log_file}" >> "${MANIFEST}"
}

run_dataset() {
  local domain="$1" entry="$2"
  local label dataset transform fusion seed run_root gpu_id
  label="${entry%%:*}"
  dataset="${entry#*:}"
  transform="$(domain_transform "${domain}")" || return 2

  for fusion in $(as_words "${FUSIONS}"); do
    for seed in $(as_words "${SEEDS}"); do
      gpu_id="$(gpu_for_job "${JOB_INDEX}")"
      JOB_INDEX=$((JOB_INDEX + 1))
      if [[ "${DRY_RUN}" -eq 1 || "${MAX_PARALLEL}" -eq 1 ]]; then
        run_one "${domain}" "${label}" "${dataset}" "${transform}" "${fusion}" "${seed}" "${gpu_id}"
      else
        wait_for_slot
        run_one "${domain}" "${label}" "${dataset}" "${transform}" "${fusion}" "${seed}" "${gpu_id}" &
      fi
    done
  done

  wait

  run_root="${RESULTS_DIR}/$(safe_name "${domain}")/$(safe_name "${label}")"
  if [[ "${DRY_RUN}" -eq 0 ]]; then
    aggregate_named_runs "${run_root}" "${run_root}/summary.csv"
  fi
}

run_domain() {
  local domain="$1"
  case "${domain}" in
    graph)
      for entry in "${GRAPH_DATASETS[@]}"; do run_dataset "${domain}" "${entry}"; done
      ;;
    hypergraph)
      for entry in "${HYPERGRAPH_DATASETS[@]}"; do run_dataset "${domain}" "${entry}"; done
      ;;
    simplex|simplicial)
      for entry in "${SIMPLEX_DATASETS[@]}"; do run_dataset "simplex" "${entry}"; done
      ;;
    cellular|cell)
      if [[ "${#CELLULAR_DATASETS[@]}" -eq 0 || -z "${CELLULAR_TRANSFORM:-}" ]]; then
        echo "Skip cellular: no cell2combinatorial transform is configured in this repository."
        return 0
      fi
      for entry in "${CELLULAR_DATASETS[@]}"; do run_dataset "cellular" "${entry}"; done
      ;;
    *) echo "Unknown domain: ${domain}" >&2; return 2 ;;
  esac
}

echo "PROJECT_ROOT=${PROJECT_ROOT}"
echo "RESULTS_DIR=${RESULTS_DIR}"
echo "DOMAINS=${DOMAINS}"
echo "FUSIONS=${FUSIONS}"
echo "DEPTH=${DEPTH} HIDDEN=${HIDDEN} LR=${LR} BATCH_SIZE=${BATCH_SIZE}"
echo "SEEDS=${SEEDS}"
echo "CUDA_DEVICES=${CUDA_DEVICES_NORMALIZED} MAX_PARALLEL=${MAX_PARALLEL}"
echo "MANIFEST=${MANIFEST}"

for domain in ${DOMAINS}; do
  run_domain "${domain}"
done

echo "Completed. Named run directories are under ${RESULTS_DIR}/<domain>/<dataset-label>/fusion_<mode>/seed_<seed>/."
echo "Manifest: ${MANIFEST}"
