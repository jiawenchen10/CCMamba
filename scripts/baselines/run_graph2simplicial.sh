#!/usr/bin/env bash
# Simplicial baselines on graph datasets lifted to simplicial complexes.

source "$(dirname "${BASH_SOURCE[0]}")/_common.sh" "$@"

MODELS="${MODELS:-simplicial/sccn simplicial/san}"
TRANSFORM="${TRANSFORM:-auto}"
TRANSFORM_DEFAULT="liftings/graph2simplicial_default"
TRANSFORM_WITH_DEGREE_FEATURES="liftings/graph2simplicial_default_with_degree_features"
DATASETS="${DATASETS:-${GRAPH_DATASETS}}"
RESULTS_ROOT="${RESULTS_ROOT:-${RESULTS_BASE}/graph2simplicial}"

run_baseline_matrix
