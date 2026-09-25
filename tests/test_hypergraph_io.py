"""Tests for flexible hypergraph benchmark loading."""

from __future__ import annotations

import importlib.util
import pickle
from pathlib import Path

import torch
from torch_geometric.data import Data


MODULE_PATH = (
    Path(__file__).resolve().parents[1]
    / "topobench"
    / "data"
    / "utils"
    / "hypergraph_io.py"
)
SPEC = importlib.util.spec_from_file_location("hypergraph_io", MODULE_PATH)
hypergraph_io = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(hypergraph_io)


def test_load_allset_pickle_layout_adds_self_edges_for_isolated_nodes(tmp_path):
    dataset_dir = tmp_path / "allset" / "toy"
    dataset_dir.mkdir(parents=True)

    with open(dataset_dir / "features.pickle", "wb") as handle:
        pickle.dump([[1.0, 0.0], [0.0, 1.0], [0.5, 0.5]], handle)
    with open(dataset_dir / "labels.pickle", "wb") as handle:
        pickle.dump([0, 1, 0], handle)
    with open(dataset_dir / "hypergraph.pickle", "wb") as handle:
        pickle.dump({"e0": [0, 1]}, handle)

    data, resolved_dir = hypergraph_io.load_hypergraph_benchmark_dataset(
        tmp_path / "allset", "toy"
    )

    assert resolved_dir == str(dataset_dir)
    assert data.x.shape == (3, 2)
    assert data.x_0.shape == (3, 2)
    assert data.y.tolist() == [0, 1, 0]
    assert data.num_hyperedges == 2
    assert data.incidence_hyperedges.shape == (3, 2)
    assert data.incidence_hyperedges.to_dense()[2, 1].item() == 1


def test_load_pyg_data_layout_normalizes_hyperedge_index(tmp_path):
    dataset_dir = tmp_path / "dhg_bench" / "toy"
    dataset_dir.mkdir(parents=True)
    pyg_data = Data(
        x=torch.eye(3),
        y=torch.tensor([0, 1, 1]),
        hyperedge_index=torch.tensor([[0, 1, 1, 2], [0, 0, 1, 1]]),
    )
    torch.save(pyg_data, dataset_dir / "data.pt")

    data, resolved_dir = hypergraph_io.load_hypergraph_benchmark_dataset(
        tmp_path / "dhg_bench", "toy"
    )

    assert resolved_dir == str(dataset_dir)
    assert torch.equal(data.x, data.x_0)
    assert data.num_hyperedges == 2
    assert data.num_class == 2
    assert data.edge_index.shape == (2, 4)
    assert data.incidence_hyperedges.is_sparse
