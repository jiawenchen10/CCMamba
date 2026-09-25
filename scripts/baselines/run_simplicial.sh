#!/usr/bin/env bash
# Simplicial-domain baselines on native simplicial data.

source "$(dirname "${BASH_SOURCE[0]}")/_common.sh" "$@"

MODELS="${MODELS:-simplicial/sccn simplicial/san}"
TRANSFORM="${TRANSFORM:-auto}"
PM25CC_TRANSFORM="liftings/graph2simplicial_default"
DATASETS="${DATASETS:-${SIMPLICIAL_DATASETS}}"
RESULTS_ROOT="${RESULTS_ROOT:-${RESULTS_BASE}/simplicial}"

run_baseline_matrix
