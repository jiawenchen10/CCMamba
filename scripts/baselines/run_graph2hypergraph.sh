#!/usr/bin/env bash
# Hypergraph baselines on graph datasets lifted to hypergraphs.

source "$(dirname "${BASH_SOURCE[0]}")/_common.sh" "$@"

MODELS="${MODELS:-hypergraph/hgnn hypergraph/allsettransformer}"
TRANSFORM="${TRANSFORM:-auto}"
TRANSFORM_DEFAULT="liftings/graph2hypergraph_default"
TRANSFORM_WITH_DEGREE_FEATURES="liftings/graph2hypergraph_default_with_degree_features"
DATASETS="${DATASETS:-${GRAPH_DATASETS}}"
RESULTS_ROOT="${RESULTS_ROOT:-${RESULTS_BASE}/graph2hypergraph}"

run_baseline_matrix
