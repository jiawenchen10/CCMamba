#!/usr/bin/env bash
# Shared helpers + dataset lists for the CCMamba-K run scripts.
# Source this from each run_*.sh:  source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
#
# Dataset lists are copy-pasted verbatim from the existing, already-working
# scripts/run_combinatorial_bimamba_vs_topotune.sh and
# scripts/run_topossm_all_script_datasets.sh, so results stay comparable
# across all CCMamba-K domain/lifting scripts.

set -u
set -o pipefail

PROJECT_ROOT="${PROJECT_ROOT:-/public/chenjiawen/HG/TopoBench}"
PYTHON_BIN="${PYTHON_BIN:-python}"
CUDA_DEVICE="${CUDA_DEVICE:-0}"
CUDA_DEVICES="${CUDA_DEVICES:-${CUDA_DEVICE}}"
export WANDB_MODE="${WANDB_MODE:-disabled}"
export PYTHONPATH="${PROJECT_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

MAX_PARALLEL="${MAX_PARALLEL:-1}"
SEEDS="${SEEDS:-0 3 5 7 9}"
DEPTHS="${DEPTHS:-2}"
# Use one shared CCMamba-K setting across every domain by default.
# Explicit environment values still override these defaults.
HIDDEN="${HIDDEN:-128}"
BATCH_SIZE="${BATCH_SIZE:-1}"
LR="${LR:-0.0005}"
RESULTS_BASE="${RESULTS_BASE:-${PROJECT_ROOT}/results/ccmamba_k}"
MAX_EPOCHS="${MAX_EPOCHS:-500}"
MIN_EPOCHS="${MIN_EPOCHS:-50}"
CHECK_VAL_EVERY="${CHECK_VAL_EVERY:-5}"
PATIENCE="${PATIENCE:-10}"

# ── Dataset lists (reused as-is from existing scripts) ──────────────────────
# scripts/run_combinatorial_bimamba_vs_topotune.sh
GRAPH_DATASETS="${GRAPH_DATASETS:-graph/MUTAG graph/PROTEINS graph/IMDB-BINARY graph/IMDB-MULTI graph/roman_empire graph/amazon_ratings graph/minesweeper graph/cocitation_cora graph/cocitation_citeseer graph/cocitation_pubmed}"

HYPERGRAPH_DATASETS="${HYPERGRAPH_DATASETS:-hypergraph/allset_20newsW100 hypergraph/allset_mushroom hypergraph/dhg_house_committees hypergraph/dhg_modelnet40 hypergraph/dhg_ntu2012 hypergraph/dhg_walmart_trips hypergraph/dhg_bail hypergraph/dhg_credit hypergraph/dhg_german hypergraph/dhg_actor hypergraph/dhg_amazon hypergraph/dhg_pokec hypergraph/cocitation_cora hypergraph/cocitation_citeseer hypergraph/cocitation_pubmed hypergraph/coauthorship_cora hypergraph/coauthorship_dblp}"

# Simplicial-domain experiments. MANTRA and Manifold40 are native simplicial
# complexes; PM25CC is evaluated through its rank-0 graph view lifted to a
# simplicial complex for the simplex-domain comparison.
SIMPLICIAL_DATASETS="${SIMPLICIAL_DATASETS:-simplicial/mantra_name_subset simplicial/mantra_genus_subset graph/pm25cc simplicial/manifold40}"

# ── Helpers ───────────────────────────────────────────────────────────────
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

if ! [[ "${MAX_PARALLEL}" =~ ^[0-9]+$ ]] || [[ "${MAX_PARALLEL}" -lt 1 ]]; then
  echo "MAX_PARALLEL must be a positive integer, got: ${MAX_PARALLEL}" >&2
  exit 2
fi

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

cd "${PROJECT_ROOT}" || exit 1
export PROJECT_ROOT

MANTRA_SUBSET_SIZE="${MANTRA_SUBSET_SIZE:-400}"
MANTRA_SUBSET_SEED="${MANTRA_SUBSET_SEED:-0}"
MANTRA_SUBSET_INDEX="${MANTRA_SUBSET_INDEX:-0}"
export MANTRA_SUBSET_SIZE MANTRA_SUBSET_SEED MANTRA_SUBSET_INDEX

MANIFOLD40_VARIANT="${MANIFOLD40_VARIANT:-original}"
MANIFOLD40_MAX_TRAIN="${MANIFOLD40_MAX_TRAIN:-20}"
MANIFOLD40_MAX_TEST="${MANIFOLD40_MAX_TEST:-5}"
export MANIFOLD40_VARIANT MANIFOLD40_MAX_TRAIN MANIFOLD40_MAX_TEST

dataset_batch_size() {
  local dataset="$1"
  case "${dataset}" in
    simplicial/manifold40) echo "${MANIFOLD40_BATCH_SIZE:-4}" ;;
    *) echo "${BATCH_SIZE}" ;;
  esac
}
