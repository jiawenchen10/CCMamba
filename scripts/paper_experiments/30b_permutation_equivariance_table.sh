#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../.."

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
DEVICE="${DEVICE:-cuda:0}"
SAMPLES="${SAMPLES:-32}"
PERMUTATIONS="${PERMUTATIONS:-100}"
SEED="${SEED:-0}"
OUT_DIR="${OUT_DIR:-results/30b_permutation_equivariance_table}"

# Fill these with trained checkpoints. The script intentionally keeps them
# separate because the four rows may come from different config families.
export GAT_CKPT="${GAT_CKPT:-}"
export CCMAMBA_S_FORWARD_CKPT="${CCMAMBA_S_FORWARD_CKPT:-}"
export CCMAMBA_S_BIMAMBA_CKPT="${CCMAMBA_S_BIMAMBA_CKPT:-}"
export CCMAMBA_K_CKPT="${CCMAMBA_K_CKPT:-}"

python scripts/paper_experiments/30b_permutation_equivariance_table.py \
  --output-dir "${OUT_DIR}" \
  --samples "${SAMPLES}" \
  --permutations "${PERMUTATIONS}" \
  --seed "${SEED}" \
  --device "${DEVICE}" \
  "$@"

echo "Done. Outputs:"
echo "  ${OUT_DIR}/permutation_equivariance_raw.csv"
echo "  ${OUT_DIR}/permutation_equivariance_table.csv"
echo "  ${OUT_DIR}/permutation_equivariance_table.tex"
echo "  ${OUT_DIR}/permutation_equivariance_summary.json"
