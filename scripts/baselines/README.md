# Baseline Scripts

These scripts follow the same launcher style as `scripts/ccmamba_k/` and
`scripts/ccmamba_s/`, but run non-CCMamba baselines.

Default model groups:

- `run_graph.sh`: `graph/gcn graph/gin graph/gat`
- `run_graph2cell.sh`: `cell/cwn cell/cccn`
- `run_graph2simplicial.sh`: `simplicial/sccn simplicial/san`
- `run_graph2hypergraph.sh`: `hypergraph/hgnn hypergraph/allsettransformer`
- `run_hypergraph.sh`: `hypergraph/hgnn hypergraph/allsettransformer hypergraph/hnhn`
- `run_simplicial.sh`: `simplicial/sccn simplicial/san`

Override models or datasets with environment variables:

```bash
MODELS="graph/gcn graph/gin" DATASETS="graph/MUTAG graph/PROTEINS" \
  bash scripts/baselines/run_graph.sh --dry-run
```
