#!/usr/bin/env bash
# CCMamba-S on native hypergraph data.

source "$(dirname "${BASH_SOURCE[0]}")/_common.sh" "$@"

MODEL_CONFIG="hypergraph/hypergraphmamba"
TRANSFORM="${TRANSFORM:-auto}"
DEPTH_KEY="model.backbone.n_layers"
DATASETS="${DATASETS:-${HYPERGRAPH_DATASETS}}"
RESULTS_ROOT="${RESULTS_ROOT:-${RESULTS_BASE}/ccmamba_s_hypergraph}"

run_matrix
