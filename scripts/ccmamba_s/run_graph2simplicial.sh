#!/usr/bin/env bash
# CCMamba-S on graph datasets lifted to simplicial complexes.

source "$(dirname "${BASH_SOURCE[0]}")/_common.sh" "$@"

MODEL_CONFIG="simplicial/smamba"
TRANSFORM="${TRANSFORM:-auto}"
TRANSFORM_DEFAULT="liftings/graph2simplicial_default"
TRANSFORM_WITH_DEGREE_FEATURES="liftings/graph2simplicial_default_with_degree_features"
DEPTH_KEY="model.backbone.n_layers"
DATASETS="${DATASETS:-${GRAPH_DATASETS}}"
RESULTS_ROOT="${RESULTS_ROOT:-${RESULTS_BASE}/ccmamba_s_graph2simplicial}"

run_matrix
