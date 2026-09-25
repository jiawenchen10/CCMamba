# Paper Experiment Scripts

This folder keeps only the paper-facing experiment scripts that are useful for
review and reproduction. Internal sweeps, stale log parsers, and exploratory
launchers were removed from the GitHub-clean package.

## Kept Scripts

- `09_efficiency_scalability_benchmark.py`: synthetic efficiency and scalability
  benchmark.
- `17_synthetic_cc_scalability.py`: synthetic combinatorial-complex scalability
  study.
- `22_graph_ccmamba_k_state_dim_ablation.sh`: CCMamba-K state dimension
  ablation.
- `23_graph_ccmamba_k_kernel_dim_ablation.sh`: CCMamba-K kernel feature
  dimension ablation.
- `24_graph2cell_ccmamba_k_max_cell_length_ablation.sh`: graph-to-cell lifting
  maximum cell length ablation.
- `25_graph_ccmamba_k_parameter_ablation_all.sh`: convenience launcher for the
  three CCMamba-K parameter ablations above.
- `26_brec_graph_expressiveness.py` and `.sh`: BREC expressiveness experiment
  for CCMamba-K graph-domain models.
- `29c_ccmamba_k_gin_all_domain.sh`: GIN-prefix CCMamba-K runs across domains.
- `30_ccmamba_s_equivariance_gap.py` and `.sh`: CCMamba-S equivariance gap
  measurement.
- `30b_permutation_equivariance_table.py` and `.sh`: permutation equivariance
  table generation.
- `30b_train_and_test_equivariance.sh`: train-and-test launcher for the
  equivariance comparison.
- `31_kernel_feature_map_ablation.sh`: kernel feature-map ablation.
- `32_matched_mixer_comparison.sh`: matched comparison of intra-rank mixers for
  Table `matched_mixer`.
- `32_collect_matched_mixer_table.py`: collect matched mixer metrics and emit
  `matched_mixer_table.tex`.

`32_matched_mixer_comparison.sh` runs benchmarks sequentially by default: all
mixers and seeds for one benchmark finish before the next benchmark starts. Set
`BENCHMARKS` to choose the ordered queue, for example:

```bash
BENCHMARKS="MUTAG PROTEINS NCI1 Cora CiteSeer PubMed MANTRA_NAME" \
CUDA_DEVICES=0,1 MAX_PARALLEL=2 \
bash scripts/paper_experiments/32_matched_mixer_comparison.sh
```

Most full training scripts assume a CUDA environment with `mamba-ssm` installed.
Use `--dry-run` where supported to inspect generated commands before launching
large runs.
