#!/usr/bin/env bash
# Run all CCMamba-S domain/lifting scripts.

set -u
set -o pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export CUDA_DEVICES="${CUDA_DEVICES:-0 1 2 3}"
export MAX_PARALLEL="${MAX_PARALLEL:-4}"

SCRIPTS=(
  run_graph.sh
  run_graph2hypergraph.sh
  run_graph2simplicial.sh
  run_graph2cell.sh
  run_hypergraph.sh
  run_simplicial.sh
)

for script in "${SCRIPTS[@]}"; do
  echo "=============================================="
  echo "RUNNING ${script}"
  echo "=============================================="
  bash "${DIR}/${script}" "$@"
  status=$?
  if [[ "${status}" -ne 0 ]]; then
    echo "!! ${script} exited with status ${status} -- continuing" >&2
  fi
done

echo "All CCMamba-S scripts finished. Check results/ccmamba_s/*/manifest.tsv."
