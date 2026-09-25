#!/usr/bin/env bash
# Run every CCMamba-K domain/lifting script in this folder, one after another.
# Each sub-script still respects its own env-var overrides (CUDA_DEVICES,
# MAX_PARALLEL, SEEDS, DEPTHS, DATASETS, ...), so you can still tune per call:
#   CUDA_DEVICES="0 1 2 3" MAX_PARALLEL=4 SEEDS="0 3" bash scripts/ccmamba_k/run_all.sh --dry-run
#
# Order: graph -> graph2hypergraph -> graph2simplicial -> graph2cell -> graph2cc
#        -> hypergraph -> hypergraph2cc -> simplicial -> simplicial2cc

set -u
set -o pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export CUDA_DEVICES="${CUDA_DEVICES:-0 1 2 3}"
export MAX_PARALLEL="${MAX_PARALLEL:-4}"

echo "CUDA_DEVICES=${CUDA_DEVICES}"
echo "MAX_PARALLEL=${MAX_PARALLEL}"

SCRIPTS=(
  run_graph.sh
  run_graph2hypergraph.sh
  run_graph2simplicial.sh
  run_graph2cell.sh
  run_graph2cc.sh
  run_hypergraph.sh
  run_hypergraph2cc.sh
  run_simplicial.sh
  run_simplicial2cc.sh
)

for script in "${SCRIPTS[@]}"; do
  echo "=============================================="
  echo "RUNNING ${script}"
  echo "=============================================="
  bash "${DIR}/${script}" "$@"
  status=$?
  if [[ "${status}" -ne 0 ]]; then
    echo "!! ${script} exited with status ${status} -- continuing with the rest" >&2
  fi
done

echo "All CCMamba-K scripts finished. Check results/ccmamba_k/*/manifest.tsv for a per-run summary."
