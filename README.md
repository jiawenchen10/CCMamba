

<h3 align="center">
CCMamba: Rank-Aware State-Space Modeling from Causal Scans to Incidence-Structured Mixing on Combinatorial Complexes
</h3>

<p align="center">
Welcome to CCMamba's GitHub repository! This repository hosts the code, data and model of CCMamba against state-of-the-art topological neural networks.
</p>

<!-- <div align="center"> -->
 




### 1. Overview and BackGround
Combinatorial Complex generalizes graphs, hypergraphs, simplicial complexes, and cellular complexes into a unified algebraic-topological structure. For detailed information, please refer to the [Building Topological Neural Networks for Topological Deep Learning](
https://doi.org/10.48550/arXiv.2304.10031), [TopoBench: A Framework for Benchmarking Topological Deep Learning](https://arxiv.org/pdf/2406.06642), and [Topological Deep Learning: Going Beyond Graph Data](https://arxiv.org/pdf/2206.00606) papers.

<p align="center">
  <img src="imgs/figure01.jpg" width="1200" alt="" align=center />
</p>

 
## Citation

If you find this repository helpful for your research, please cite our paper. 

```tex
@inproceedings{chen2026ccmamba,
  title={CCMamba: Rank-Aware State-Space Modeling from Causal Scans to Incidence-Structured Mixing on Combinatorial Complexes},
  author        = {Chen, Jiawen and Shao, Qi and Zhou, Mingtong and Wei, Mengli and Chen, Duxin and Yu, Wenwu},
  booktitle={The Fifteenth International International Conference on Learning Representations},
  year={2027}
}


```

 
**Abstract**: Selective state space models (SSMs) rely on ordered scans, whereas combinatorial complexes, a general framework encompassing graphs, hypergraphs, simplicial complexes, and cellular complexes, have no canonical ordering of their cells. Imposing a linearization, as in existing Graph Mamba approaches, can introduce order dependence because causal selective scans induce position-dependent, block lower-triangular mixing. We study this mismatch by separating the support of a mixing operator from its factorized content-dependent interactions, and introduce Combinatorial Complex Mamba (CCMamba), a rank-aware framework that combines incidence-based cross-rank lifting with two complementary structured mixers. CCMamba-S preserves bidirectional selective SSM scans and efficient fused sequence processing, while remaining sensitive to the chosen within-rank ordering. CCMamba-K instead replaces causal sequence support with incidence-supported, index-free structural gating and factorized kernel mixing, providing permutation-equivariant mixing without requiring a cell linearization. We characterize the order sensitivity of causal scans, establish the permutation equivariance and structural factorization of CCMamba-K, and give a conditional characterization of its expressive power under explicit assumptions. Experiments across graph, hypergraph, simplicial-complex, and cellular-complex benchmarks show that CCMamba achieves competitive predictive performance, with memory and runtime advantages over the evaluated attention-based baselines in several higher-order settings.
 
- **CCMamba-S** uses forward or bidirectional selective scans. It targets efficient long-range propagation, but a causal scan is order-sensitive and is not permutation equivariant by construction.
- **CCMamba-K** replaces index-dependent scanning with structural-kernel aggregation. Its coefficients are constructed from local structural relations and features, with the goal of recovering permutation-stable higher-order mixing.



 

 
## 2. Supported data domains and models

| Domain | CCMamba-S configuration | CCMamba-K configuration | Main structure |
|---|---|---|---|
| Graph | `graph/gmamba` | `graph/gmamba_k` | Nodes and graph edges |
| Hypergraph | `hypergraph/hypergraphmamba` | `hypergraph/hypergraphmamba_k` | Nodes and hyperedges |
| Simplicial complex | `simplicial/smamba` | `simplicial/smamba_k` | Rank-0, rank-1, and rank-2 simplices |
| Cellular complex | `cell/ccmamba` | `cell/ccmamba_k` | Nodes, edges, and lifted cells |
| Combinatorial complex | `combinatorial/topossm` | `combinatorial/ccmamba_k` | Rank-aware incidence and adjacency neighborhoods |

 

Model configurations are stored in `configs/model/<domain>/`; implementations are stored in `models/nn/<domain>/`.

## 3. Datasets

| Family | Examples | Task level | Current split source |
|---|---|---|---|
| TU graph datasets | MUTAG, PROTEINS, NCI1, NCI109, IMDB-BINARY, IMDB-MULTI, REDDIT-BINARY | Graph classification | Generated random splits; see the protocol warning below |
| Heterophilous graphs | Roman-empire, Amazon-ratings, Minesweeper, Tolokers, Questions | Node classification | Current pipeline regenerates random splits |
| Citation graphs | Cora, Citeseer, PubMed | Node classification | Current pipeline regenerates random splits |
| OGB graph property datasets | molhiv, molbbbp, moltox21, molpcba, molesol, mollipo, molchembl, code2 | Graph classification/regression | Official fixed split where provided by OGB |
| Molecular regression | ZINC, AQSOL, QM9 | Graph regression | Fixed dataset split; QM9 uses a frozen 80/10/10 split |
| Native hypergraphs | Coauthorship, cocitation, AllSet, and DHG datasets | Node classification | Dataset-specific |
| Simplicial manifolds | MANTRA and Manifold40 | Complex classification | MANTRA random split; Manifold40 official train/test split |
| Native combinatorial complexes | PM25CC | Node regression | Frozen 70/15/15 masks by default |

Dataset configurations are stored in `configs/dataset/<domain>/`. Generated data, processed liftings, and neighborhood caches are stored under `datasets/` according to the configured paths.



## 4. Training and experiments

### 4.1 Main experiments

The main experimental runs are launched from the `scripts/` folder and are organized by domain and model family. Each launcher calls `python -m topobench`, expands the requested dataset-depth-seed grid, and writes job logs and a `manifest.tsv` file under `results/`.

| Launcher | Main model family | Typical use |
|---|---|---|
| `bash scripts/ccmamba_k/run_graph.sh` | `graph/gmamba_k` | Native graph classification benchmarks |
| `bash scripts/ccmamba_k/run_graph2hypergraph.sh` | `hypergraph/hypergraphmamba_k` | Graph-to-hypergraph lifts |
| `bash scripts/ccmamba_k/run_graph2simplicial.sh` | `simplicial/smamba_k` | Graph-to-simplicial lifts |
| `bash scripts/ccmamba_k/run_graph2cell.sh` | `cell/ccmamba_k` | Graph-to-cell liftings |
| `bash scripts/ccmamba_k/run_hypergraph.sh` | `hypergraph/hypergraphmamba_k` | Native hypergraph benchmarks |
| `bash scripts/ccmamba_k/run_simplicial.sh` | `simplicial/smamba_k` | Native simplicial benchmarks |
| `bash scripts/ccmamba_s/run_graph.sh` | `graph/gmamba` | CCMamba-S graph benchmarks |
| `bash scripts/baselines/run_graph.sh` | `graph/gcn`, `graph/gin`, `graph/gat` | Baseline comparisons |

Typical launch patterns:

```bash
# dry run only
bash scripts/ccmamba_k/run_all.sh 
bash scripts/ccmamba_s/run_all.sh 
bash scripts/baselines/run_graph.sh 

# main run with explicit settings
DATASETS="graph/MUTAG graph/PROTEINS" \
SEEDS="0 3 5 7 9" \
DEPTHS="2 3" \
CUDA_DEVICES="0 1" \
MAX_PARALLEL=2 \
bash scripts/ccmamba_k/run_graph.sh
```

The most commonly overridden environment variables are `DATASETS`, `SEEDS`, `DEPTHS`, `CUDA_DEVICES`, `MAX_PARALLEL`, `HIDDEN`, `LR`, `BATCH_SIZE`, `MAX_EPOCHS`, `MIN_EPOCHS`, `CHECK_VAL_EVERY`, `PATIENCE`, and `RESULTS_ROOT`.

### 4.2 Ablation and parameter experiments

The ablation and parameter studies are organized under `scripts/ablation/` and `scripts/params/`. These scripts keep the non-ablated settings, split protocol, and training budget fixed while varying one factor at a time so that the effect of the ablated or scanned variable can be inspected cleanly.

| Category | Directory | Example script | Ablated or scanned factor |
|---|---|---|---|
| Parameter studies | `scripts/params/` | `25_graph_ccmamba_k_parameter_ablation_all.sh` | state dimension, kernel dimension, max cell length |
| Lifting and architecture variants | `scripts/ablation/` | `19_ccmamba_k_lifting_ablation.sh` | lifting choice and CCMamba-K variants |
| Gate expressivity | `scripts/ablation/` | `32_gate_expressivity_ablation.sh` | uniform / structural / dynamic / full gate modes |
| Structural and component ablations | `scripts/ablation/` | `13_table1_factorial_ablation.sh` | factorial component interactions |
| Main-table gate ablation | `scripts/ablation/` | `33_graph_main_table_gate_ablation.sh` | graph gate ablation on major benchmarks |

Representative commands:

```bash
# run the parameter sweep bundle
CUDA_DEVICE=0 \
SEEDS="0 3 5 7 9" \
bash scripts/params/25_graph_ccmamba_k_parameter_ablation_all.sh 

# run a gate expressivity ablation
CUDA_DEVICE=0 \
SEEDS="0 3 5 7 9" \
bash scripts/ablation/32_gate_expressivity_ablation.sh 
```

All ablation and parameter scripts should be evaluated using validation metrics. Test metrics must not be used to select hyperparameters, ablation variants, or the checkpoint used for reporting.

## 5. Quick start

Run commands from the repository root, where `.project-root` is located.

### 5.1 Graph models

```bash
# CCMamba-S
python -m topobench \
  model=graph/gmamba \
  dataset=graph/MUTAG \
  logger=csv

# CCMamba-K
python -m topobench \
  model=graph/gmamba_k \
  dataset=graph/MUTAG \
  logger=csv
```

### 5.2 Lift a graph dataset to a higher-order domain

##### Structural Liftings

The structural lifting is responsible for the transformation of the underlying relationships or elements of the data. For instance, it might determine how nodes and edges in a graph are mapped into triangles and tetrahedra in a simplicial complex. This structural transformation can be further categorized into connectivity-based, where the mapping relies solely on the existing connections within the data, and feature-based, where the data's inherent properties or features guide the new structure.

We enumerate below the structural liftings currently implemented in `TopoBench`; please check out the provided description links for further details. 

**Remark:**: Most of these liftings are adaptations of winner submissions of the ICML TDL Challenge 2024 ([paper](https://proceedings.mlr.press/v251/bernardez24a.html) | [repo](https://github.com/pyt-team/challenge-icml-2024)); see the [Structural Liftings wiki](https://github.com/geometric-intelligence/TopoBench/wiki/Structural-Liftings) for a complete list of compatible liftings.

#####  Graph to Simplicial Complex
| Name | Type | Description |
| --- | --- | --- |
|   DnD Lifting  |   Feature-based  |  [Wiki page](https://github.com/geometric-intelligence/TopoBench/wiki/DnD-Lifting-(Graph-to-Simplicial))   |
|  Random Latent Clique Lifting   |   Connectivity-based  |   [Wiki page](https://github.com/geometric-intelligence/TopoBench/wiki/Random-Latent-Clique-Lifting-(Graph-to-Simplicial))  |
|  Line Lifting   |   Connectivity-based  |  [Wiki page](https://github.com/geometric-intelligence/TopoBench/wiki/Line-Lifting-(Graph-to-Simplicial))   |
|  Neighbourhood Complex Lifting   |   Connectivity-based  |   [Wiki page](https://github.com/geometric-intelligence/TopoBench/wiki/Neighbourhood-Complex-Lifting-(Graph-to-Simplicial))  |
|  Graph Induced Lifting   |   Connectivity-based  |  [Wiki page](https://github.com/geometric-intelligence/TopoBench/wiki/Graph-Induced-Lifting-(Graph-to-Simplicial))   |
|  Eccentricity Lifting  |  Connectivity-based  |  [Wiki page](https://github.com/geometric-intelligence/TopoBench/wiki/Eccentricity-Lifting-(Graph-to-Simplicial))  |
| Feature based Rips Complex  | Both connectivity and feature-based  |  [Wiki page](https://github.com/geometric-intelligence/TopoBench/wiki/Feature%E2%80%90Based-Rips-Complex-(Graph-to-Simplicial)) |
| Clique Lifting | Connectivity-based | [Wiki page](https://github.com/geometric-intelligence/TopoBench/wiki/Clique-Lifting-(Graph-to-Simplicial)) |
| K-hop Lifting | Connectivity-based | [Wiki page](https://github.com/geometric-intelligence/TopoBench/wiki/KHop-Lifting-(Graph-to-Simplicial)) |

##### Graph to Cell Complex
| Name | Type | Description |
| --- | --- | --- |
|  Discrete Configuration Complex  | Connectivity-based  |  [Wiki page](https://github.com/geometric-intelligence/TopoBench/wiki/Discrete-Configuration-Complex-(Graph-to-Cell))  |
|  Cycle Lifting  | Connectivity-based  |  [Wiki page](https://github.com/geometric-intelligence/TopoBench/wiki/Cycle-Lifting-(Graph-to-Cell))  |



##### Feature Liftings

Feature liftings address the transfer of data attributes or features during mapping, ensuring that the properties associated with the data elements are consistently preserved in the new representation.

| Name                | Description                                                                 | Supported Domains |
|---------------------|-----------------------------------------------------------------------------|-------------------|
| ProjectionSum       | Projects r-cell features of a graph to r+1-cell structures utilizing incidence matrices /(B_{r}/). | All  |
| ConcatenationLifting | Concatenate r-cell features to obtain r+1-cell features.                   | Simplicial        |



```bash
# Graph to hypergraph
python -m topobench \
  model=hypergraph/hypergraphmamba_k \
  dataset=graph/MUTAG \
  transforms=exp_hypergraph/g2h_khop \
  logger=csv

# Graph to simplicial complex
python -m topobench \
  model=simplicial/smamba_k \
  dataset=graph/MUTAG \
  transforms=exp_simplicial/g2s_clique \
  logger=csv

# Graph to cellular complex
python -m topobench \
  model=cell/ccmamba_k \
  dataset=graph/MUTAG \
  transforms=exp_cell/g2c_cycle \
  logger=csv
```

### 5.3 Native higher-order data

```bash
# MANTRA simplicial classification
MANTRA_SUBSET_SIZE=4000 python -m topobench \
  model=simplicial/smamba_k \
  dataset=simplicial/mantra_name_subset \
  logger=csv

# Native PM2.5 combinatorial-complex regression
python -m topobench \
  model=combinatorial/ccmamba_k \
  dataset=combinatorial/pm25cc \
  logger=csv
```

### 5.4 Repeated runs

Keep the model initialization seed separate from the data split identifier. For a fixed split, repeat only `seed`:

```bash
python -m topobench --multirun \
  model=graph/gmamba_k \
  dataset=graph/ogbg-molhiv \
  dataset.split_params.data_seed=0 \
  seed=0,3,5,7,9 \
  logger=csv
```

Do not use a comma-separated `dataset.split_params.data_seed` as a substitute for five initialization seeds. 

## 6. Experiment scripts

Paper experiments are organized under `scripts/paper_experiments/`.

### 6.1 Main benchmarks and diagnostics

| Script | Purpose |
|---|---|
| `01_depth_scaling_graph.sh` | Graph depth scaling |
| `02_depth_scaling_hypergraph.sh` | Hypergraph depth scaling |
| `03_depth_scaling_simplicial.sh` | Simplicial depth scaling |
| `06_graph_classification_real_data.sh` | Real graph-classification experiments |
| `07_long_range_heterophilic.sh` | Long-range and heterophilous benchmarks |
| `08_mantra_global_invariants.sh` | MANTRA global-invariant tasks |
| `09_efficiency_scalability_benchmark.py` | Synthetic efficiency benchmark |
| `10_real_data_energy_sensitivity_probe.py` | Energy and sensitivity diagnostics |
| `17_synthetic_cc_scalability.py` | Synthetic combinatorial-complex scalability |
| `26_brec_graph_expressiveness.py` | BREC/SR25 structural expressiveness |
| `29c_ccmamba_k_gin_all_domain.sh` | GIN-enhanced CCMamba-K across domains |
| `30b_train_and_test_equivariance.sh` | Train and evaluate permutation sensitivity/equivariance |

The complete index is maintained in `scripts/paper_experiments/README.md`.

### 6.2 Parameter studies

Parameter sensitivity scripts are stored in `scripts/paper_experiments/params/`:

| Script | Parameter |
|---|---|
| `20_ccmamba_k_input_dim_ablation.sh` | Input/hidden feature dimension |
| `22_graph_ccmamba_k_state_dim_ablation.sh` | State dimension |
| `23_graph_ccmamba_k_kernel_dim_ablation.sh` | Kernel feature dimension |
| `24_graph2cell_ccmamba_k_max_cell_length_ablation.sh` | Maximum lifted cell length |
| `25_graph_ccmamba_k_parameter_ablation_all.sh` | Runs experiments 22, 23, and 24 |
| `31_kernel_feature_map_ablation.sh` | Kernel feature-map family and dimension |

```bash
CUDA_DEVICE=0 \
SEEDS="0 3 5 7 9" \
bash scripts/paper_experiments/params/25_graph_ccmamba_k_parameter_ablation_all.sh
```

### 6.3 Structural ablations

Structural and component ablations are stored in `scripts/paper_experiments/ablation/`:

| Group | Scripts |
|---|---|
| Ordering and rank aggregation | `04`, `05`, `18` |
| Factorial/component ablations | `13`, `14`, `15`, `16` |
| CCMamba-K improvements and liftings | `19_ccmamba_k_*` |
| Normalization | `30_aggregate_normalization_layernorm_ablation.sh` |
| Structural coefficient gates | `32_gate_expressivity_ablation.sh`, `33_graph_main_table_gate_ablation.sh` |

```bash
CUDA_DEVICE=0 \
SEEDS="0 3 5 7 9" \
bash scripts/paper_experiments/ablation/32_gate_expressivity_ablation.sh
```

Every script accepts its documented environment-variable overrides. Check server-specific defaults such as `PROJECT_ROOT`, `PYTHON_BIN`, `CUDA_DEVICE`, and `RESULTS_ROOT` before a formal run. Start with `--dry-run` or a one-epoch smoke test when supported.

## 7. Evaluation protocol

The central rules are:

1. Hyperparameters, early stopping, and checkpoints are selected using validation data only.
2. Test results never select a hyperparameter, depth, kernel map, seed, fold, checkpoint, or ablation variant.
3. Split, subset, and model-initialization seeds are recorded separately.
4. Main benchmark results use arithmetic mean and sample standard deviation; maximum-over-seeds is not a main-table statistic.
5. Rerun baselines and literature-quoted values are visibly distinguished.
6. Failed, excluded, timed-out, and OOM runs remain in the experiment manifest.

Important current limitations:

- TU configurations currently use random 50/25/25 splits. The inactive `k: 10` field does not mean that 10-fold cross-validation was performed.
- The existing `k_fold_split()` must be corrected before formal use because its validation and test indices overlap.
- Heterophilous and Planetoid loaders currently pass through a split path that regenerates masks instead of preserving official masks.
- Manifold40 defaults to a 20-train/5-test smoke subset; formal results must use the full official split.

Results obtained before these issues are corrected are development results, not final paper benchmarks.

## 8. Results and output layout

Hydra run outputs normally contain:

```text
<run directory>/
|-- .hydra/                  # composed config and overrides
|-- checkpoints/            # best validation checkpoint
|-- csv/version_*/metrics.csv
`-- execution log
```

For every formal experiment, retain:

- the complete Hydra configuration and overrides;
- split, subset, and model seeds;
- the best validation epoch and checkpoint;
- exactly one final test record per run;
- runtime and peak GPU-memory measurements when relevant;
- a manifest containing completed, failed, excluded, timeout, and OOM states.

Use `scripts/paper_experiments/11_aggregate_multirun_results.py` only after confirming that its aggregation unit matches the protocol. Fold-by-seed experiments must first average seeds within each fold and then compute uncertainty across folds.

## 9. Repository layout

```text
CCMamba/
|-- configs/
|   |-- dataset/             # dataset and split configurations
|   |-- model/               # model configurations by domain
|   |-- transforms/          # graph-to-higher-order liftings
|   `-- trainer/             # Lightning trainer configurations
|-- models/nn/
|   |-- graph/
|   |-- hypergraph/
|   |-- simplicial/
|   |-- cell/
|   `-- combinatorial/
|-- topobench/               # training, data, loss, metrics, and wrappers
|-- scripts/
|   |-- analysis/            # result aggregation and white-box diagnostics
|   `-- paper_experiments/
|       |-- params/          # parameter sensitivity studies
|       `-- ablation/        # structural and component ablations
|-- utils/                   # oversmoothing and oversquashing utilities
|-- PROJECT.md               # project goals, status, decisions, risks, and next steps
|-- EXPERIMENT_PROTOCOL.md   # strict dataset/model-selection protocol
`-- experiment_protocol_table.tex
```

## 10. Baselines

Representative baselines available through the repository include:

- **Graphs:** GCN, GAT, GIN, GraphGPS, and additional graph-domain baselines.
- **Hypergraphs:** HyperGCN, HyperGAT, UniGNNII, UniGIN, UniSAGE, AllSet, and EDGNN.
- **Simplicial complexes:** SCN, SAN, SCCN, SCCNN, and SIN.
- **Cellular complexes:** CAN, CCCN, CCXN, and CWN.
- **Combinatorial complexes:** TopoTune, TopoSSM, and gated/kernel variants.

For paper tables, label every baseline as either rerun in this repository or quoted from the literature. Equal-budget fairness claims apply only to rerun baselines using the same split, tuning budget, stopping rule, and reporting unit.

## 11. References

- Hajij et al., [Topological Deep Learning: Going Beyond Graph Data](https://arxiv.org/abs/2206.00606).
- Papillon et al., [Architectures of Topological Deep Learning: A Survey of Topological Neural Networks](https://arxiv.org/abs/2304.10031).
- Santoro et al., [TopoBench: A Framework for Benchmarking Topological Deep Learning](https://arxiv.org/abs/2406.06642).
- Hajij et al., [TopoX: A Suite of Python Packages for Machine Learning on Topological Domains](https://arxiv.org/abs/2402.02441).

  
