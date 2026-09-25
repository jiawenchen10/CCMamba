#!/usr/bin/env bash
# Graph-domain baselines on native graph data.

source "$(dirname "${BASH_SOURCE[0]}")/_common.sh" "$@"

MODELS="${MODELS:-graph/gcn graph/gin graph/gat}"
TRANSFORM="${TRANSFORM:-auto}"
DATASETS="${DATASETS:-${GRAPH_DATASETS}}"
RESULTS_ROOT="${RESULTS_ROOT:-${RESULTS_BASE}/graph}"

run_baseline_matrix
