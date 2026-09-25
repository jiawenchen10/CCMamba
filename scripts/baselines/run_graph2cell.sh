#!/usr/bin/env bash
# Cell-complex baselines on graph datasets lifted to cell complexes.

source "$(dirname "${BASH_SOURCE[0]}")/_common.sh" "$@"

MODELS="${MODELS:-cell/cwn cell/cccn}"
TRANSFORM="${TRANSFORM:-auto}"
TRANSFORM_DEFAULT="exp_cell/g2c_cycle"
TRANSFORM_WITH_DEGREE_FEATURES="exp_cell/g2c_cycle_with_degree_features"
DATASETS="${DATASETS:-${GRAPH_DATASETS}}"
RESULTS_ROOT="${RESULTS_ROOT:-${RESULTS_BASE}/graph2cell}"

run_baseline_matrix
