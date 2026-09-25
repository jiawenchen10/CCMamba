# CCMamba

This repository contains the core implementation used for the CCMamba submission.
It is a cleaned research-code release focused on the proposed CCMamba models and
the minimal training pipeline needed to reproduce the main experiments.

The code builds on the TopoBench training interface, but unnecessary internal
experiment logs, checkpoints, exploratory scripts, and paper-figure artifacts
have been removed to keep the repository reviewer-facing.

## Contents

- `models/`: CCMamba model implementations and closely related baselines.
- `configs/`: Hydra configurations for datasets, models, transforms, trainers,
  optimizers, and logging.
- `topobench/`: Lightweight training, data, transform, wrapper, readout, and
  evaluation pipeline.
- `scripts/ccmamba_k/`: Main CCMamba-K reproduction scripts across graph,
  cellular, simplicial, hypergraph, and combinatorial domains.
- `scripts/ccmamba_s/`: CCMamba-S reproduction scripts matching the
  `ccmamba_k` launcher structure.
- `scripts/baselines/`: Reviewer-facing baseline scripts grouped by domain.
- `scripts/paper_experiments/`: A curated subset of paper-specific experiments
  and analysis scripts.
- `tests/`: Focused regression and equivariance tests for the core models.
- `TopoNetX/toponetx/`: Vendored TopoNetX source used by the native
  combinatorial-complex utilities.

## Installation

Create a Python environment, then install the dependencies listed in
`requirements.txt`.

```bash
pip install -r requirements.txt
```

The Mamba-based models require `mamba-ssm`. For GPU experiments, install PyTorch
and PyG packages matching the local CUDA version before running the full
training scripts.

## Quick Start

Run a small graph-domain CCMamba-K experiment:

```bash
python -m topobench model=graph/gmamba_k dataset=graph/MUTAG logger=csv trainer=cpu
```

Run the cellular CCMamba-K variant with graph-to-cell lifting:

```bash
python -m topobench model=cell/ccmamba_k dataset=graph/MUTAG transforms=exp_cell/g2c_cycle logger=csv trainer=cpu
```

For GPU runs, use `trainer=gpu` and set `CUDA_VISIBLE_DEVICES` as needed.

## Main Scripts

The primary reproduction entry points are:

```bash
bash scripts/ccmamba_k/run_all.sh
bash scripts/ccmamba_s/run_all.sh
bash scripts/baselines/run_all.sh
```

You can also run individual groups:

```bash
bash scripts/ccmamba_k/run_graph.sh
bash scripts/ccmamba_k/run_graph2cell.sh
bash scripts/ccmamba_k/run_graph2simplicial.sh
bash scripts/ccmamba_k/run_graph2hypergraph.sh
bash scripts/ccmamba_k/run_simplicial.sh
bash scripts/ccmamba_k/run_hypergraph.sh
bash scripts/ccmamba_s/run_graph.sh
bash scripts/baselines/run_graph.sh
```

Selected paper experiments are documented in
`scripts/paper_experiments/README.md`.

## Tests

The repository includes lightweight tests for permutation equivariance and
wrapper behavior:

```bash
pytest tests
```

Some tests require CUDA and `mamba-ssm`; CPU-only environments may skip or fail
those GPU-dependent checks.

## Cleanup Policy

This release intentionally excludes:

- raw training logs and checkpoints,
- local datasets and generated result folders,
- exploratory notebooks and figure-generation artifacts,
- obsolete sweep scripts that are not part of the main submission.

The goal is to make the GitHub repository easy for reviewers to inspect while
preserving the code paths needed to run the core CCMamba experiments.
