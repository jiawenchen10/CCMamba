#!/usr/bin/env bash
# CCMamba-S on native graph data.

source "$(dirname "${BASH_SOURCE[0]}")/_common.sh" "$@"

MODEL_CONFIG="graph/gmamba"
TRANSFORM="${TRANSFORM:-auto}"
DEPTH_KEY="model.backbone.num_layers"
DATASETS="${DATASETS:-${GRAPH_DATASETS}}"
RESULTS_ROOT="${RESULTS_ROOT:-${RESULTS_BASE}/ccmamba_s_graph}"

run_matrix
