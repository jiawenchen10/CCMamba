#!/usr/bin/env bash
# Hypergraph-domain baselines on native hypergraph data.

source "$(dirname "${BASH_SOURCE[0]}")/_common.sh" "$@"

MODELS="${MODELS:-hypergraph/hgnn hypergraph/allsettransformer hypergraph/hnhn}"
TRANSFORM="${TRANSFORM:-auto}"
DATASETS="${DATASETS:-${HYPERGRAPH_DATASETS}}"
RESULTS_ROOT="${RESULTS_ROOT:-${RESULTS_BASE}/hypergraph}"

run_baseline_matrix
