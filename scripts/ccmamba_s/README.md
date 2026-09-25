# CCMamba-S Scripts

These scripts mirror `scripts/ccmamba_k/`, but use the sequence-based CCMamba-S
configurations:

- `graph/gmamba`
- `cell/ccmamba`
- `simplicial/smamba`
- `hypergraph/hypergraphmamba`

Examples:

```bash
bash scripts/ccmamba_s/run_graph.sh --dry-run
bash scripts/ccmamba_s/run_graph2cell.sh --dry-run
CUDA_DEVICES="0 1 2 3" MAX_PARALLEL=4 bash scripts/ccmamba_s/run_all.sh
```
