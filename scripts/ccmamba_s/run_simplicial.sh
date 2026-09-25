#!/usr/bin/env bash
# CCMamba-S on native simplicial-domain data.

source "$(dirname "${BASH_SOURCE[0]}")/_common.sh" "$@"

MODEL_CONFIG="simplicial/smamba"
TRANSFORM="${TRANSFORM:-auto}"
PM25CC_TRANSFORM="liftings/graph2simplicial_default"
DEPTH_KEY="model.backbone.n_layers"
DATASETS="${DATASETS:-${SIMPLICIAL_DATASETS}}"
RESULTS_ROOT="${RESULTS_ROOT:-${RESULTS_BASE}/ccmamba_s_simplicial}"

run_matrix
