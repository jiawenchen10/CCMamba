# Scripts

Reviewer-facing launchers are organized into three groups:

- `ccmamba_k/`: CCMamba-K experiments across graph, cell, simplicial,
  hypergraph, and combinatorial settings.
- `ccmamba_s/`: CCMamba-S experiments with the same launcher style as
  `ccmamba_k/`.
- `baselines/`: non-CCMamba baselines grouped by domain and lifting.
- `paper_experiments/`: curated paper-specific ablations and analysis scripts.

Each main launcher supports `--dry-run`:

```bash
bash scripts/ccmamba_k/run_graph.sh --dry-run
bash scripts/ccmamba_s/run_graph2cell.sh --dry-run
bash scripts/baselines/run_graph.sh --dry-run
```

Use environment variables such as `DATASETS`, `MODELS`, `SEEDS`, `DEPTHS`,
`CUDA_DEVICES`, and `MAX_PARALLEL` to restrict runs.
