#!/usr/bin/env bash
# CCMamba-S on graph datasets lifted to hypergraphs.

source "$(dirname "${BASH_SOURCE[0]}")/_common.sh" "$@"

MODEL_CONFIG="hypergraph/hypergraphmamba"
TRANSFORM="${TRANSFORM:-auto}"
TRANSFORM_DEFAULT="liftings/graph2hypergraph_default"
TRANSFORM_WITH_DEGREE_FEATURES="liftings/graph2hypergraph_default_with_degree_features"
DEPTH_KEY="model.backbone.n_layers"
DATASETS="${DATASETS:-${GRAPH_DATASETS}}"
RESULTS_ROOT="${RESULTS_ROOT:-${RESULTS_BASE}/ccmamba_s_graph2hypergraph}"

run_matrix
