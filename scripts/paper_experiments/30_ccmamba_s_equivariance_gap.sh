#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-/public/chenjiawen/HG/TopoBench}"
PYTHON_BIN="${PYTHON_BIN:-/home/chenjiawen/miniconda3/envs/eqmb/bin/python}"
RESULTS_ROOT="${RESULTS_ROOT:-${PROJECT_ROOT}/results/30_ccmamba_s_equivariance_gap}"
DEVICE="${DEVICE:-cuda:0}"
CHECKPOINT="${CHECKPOINT:-}"
SANITY="${SANITY:-0}"
CHECKPOINT_CELL="${CHECKPOINT_CELL:-${CHECKPOINT}}"
CHECKPOINT_SIMPLICIAL="${CHECKPOINT_SIMPLICIAL:-${CHECKPOINT}}"
CHECKPOINT_GRAPH="${CHECKPOINT_GRAPH:-${CHECKPOINT}}"
CHECKPOINT_HYPERGRAPH="${CHECKPOINT_HYPERGRAPH:-${CHECKPOINT}}"
SAMPLES="${SAMPLES:-32}"
PERMUTATIONS="${PERMUTATIONS:-100}"
SEED="${SEED:-0}"

DATASETS="${DATASETS:-graph/MUTAG graph/PROTEINS graph/IMDB-BINARY graph/NCI1}"

cd "${PROJECT_ROOT}"
mkdir -p "${RESULTS_ROOT}/logs"

for domain in cell simplicial graph hypergraph; do
  checkpoint_var="CHECKPOINT_${domain^^}"
  checkpoint="${!checkpoint_var}"
  for dataset in ${DATASETS}; do
    name="${dataset//\//_}"
    log="${RESULTS_ROOT}/logs/${domain}_${name}.log"
    echo "Running domain=${domain} dataset=${dataset}"
    cmd=("${PYTHON_BIN}" scripts/paper_experiments/30_ccmamba_s_equivariance_gap.py
      --domain "${domain}" --dataset "${dataset}" --output-dir "${RESULTS_ROOT}"
      --samples "${SAMPLES}" --permutations "${PERMUTATIONS}" --seed "${SEED}" --device "${DEVICE}")
    if [[ -n "${checkpoint}" ]]; then
      cmd+=(--checkpoint "${checkpoint}")
    elif [[ "${SANITY}" == "1" ]]; then
      cmd+=(--sanity)
    else
      echo "Missing CHECKPOINT for domain=${domain} dataset=${dataset}; set SANITY=1 only for a smoke test." >&2
      exit 2
    fi
    "${cmd[@]}" > "${log}" 2>&1
  done
done

echo "Finished. Results: ${RESULTS_ROOT}"
