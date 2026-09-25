#!/usr/bin/env bash
# CCMamba-S on graph datasets lifted to cell complexes.

source "$(dirname "${BASH_SOURCE[0]}")/_common.sh" "$@"

MODEL_CONFIG="cell/ccmamba"
TRANSFORM="${TRANSFORM:-auto}"
TRANSFORM_DEFAULT="exp_cell/g2c_cycle"
TRANSFORM_WITH_DEGREE_FEATURES="exp_cell/g2c_cycle_with_degree_features"
DEPTH_KEY="model.backbone.n_layers"
DATASETS="${DATASETS:-${GRAPH_DATASETS}}"
RESULTS_ROOT="${RESULTS_ROOT:-${RESULTS_BASE}/ccmamba_s_graph2cell}"

run_matrix
