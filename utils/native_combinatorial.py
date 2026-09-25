"""Utilities for native combinatorial-complex construction.

The design follows the data idea used in ETNN: define cells directly from
domain objects, assign ranks explicitly, then derive incidence/adjacency from
the resulting combinatorial complex.
"""

from __future__ import annotations

from collections.abc import Iterable

import networkx as nx
import torch
import torch_geometric
from toponetx.classes import CombinatorialComplex


def standardize_cc(data: torch_geometric.data.Data) -> torch_geometric.data.Data:
    """Standardize rank-wise features and graph labels in-place."""
    for key, tensor in list(data.items()):
        if not torch.is_tensor(tensor):
            continue
        if key.startswith("x_") and tensor.numel() > 0:
            values = tensor.float()
            for col in range(values.shape[1]):
                column = values[:, col]
                if column.unique().shape[0] <= 2:
                    continue
                std = column.std()
                if std > 0:
                    values[:, col] = (column - column.mean()) / std
            setattr(data, key, values)
        elif key == "y" and tensor.numel() > 1:
            std = tensor.float().std()
            if std > 0:
                data.y = (tensor.float() - tensor.float().mean()) / std
        elif key == "pos" and tensor.numel() > 0:
            denom = tensor.amax(0) - tensor.amin(0)
            denom[denom == 0] = 1
            data.pos = (tensor - tensor.amin(0)) / denom
    return data


def add_pos_to_x0(data: torch_geometric.data.Data) -> torch_geometric.data.Data:
    """Append node coordinates to rank-0 features."""
    if not hasattr(data, "pos"):
        return data
    if not hasattr(data, "x_0"):
        data.x_0 = data.x
    data.x_0 = torch.cat([data.x_0, data.pos.to(data.x_0.device)], dim=1)
    return data


def add_virtual_node(data: torch_geometric.data.Data) -> torch_geometric.data.Data:
    """Append one virtual rank-0 node and extend common node-level fields."""
    if not hasattr(data, "x_0"):
        data.x_0 = data.x
    node_count = data.x_0.size(0)
    data.x_0 = torch.cat([data.x_0, data.x_0.mean(dim=0, keepdim=True)], dim=0)
    if hasattr(data, "pos"):
        data.pos = torch.cat([data.pos, data.pos.mean(dim=0, keepdim=True)], dim=0)
    data.virtual_node_id = torch.tensor([node_count], dtype=torch.long)
    for name in ("training_mask", "validation_mask", "test_mask", "observed_mask"):
        if hasattr(data, name):
            mask = getattr(data, name)
            setattr(data, name, torch.cat([mask, mask.new_zeros(1)]))
    return data


def native_cc_from_rank_cells(
    data: torch_geometric.data.Data,
    rank_cells: dict[int, Iterable[Iterable[int]]],
    complex_dim: int = 3,
    neighborhoods: list[str] | None = None,
) -> dict:
    """Build TopoBench combinatorial fields from explicit rank cells."""
    from topobench.data.utils.utils import get_combinatorial_complex_connectivity

    complex_ = CombinatorialComplex(graph_based=False)
    for rank in sorted(rank_cells):
        cells = [tuple(sorted(set(cell))) for cell in rank_cells[rank]]
        cells = [cell for cell in cells if len(cell) > 0]
        if cells:
            complex_.add_cells_from(cells, ranks=rank)

    lifted = get_combinatorial_complex_connectivity(
        complex_, complex_dim, neighborhoods=neighborhoods
    )
    lifted["x_0"] = data.x if hasattr(data, "x") else data.x_0
    return lifted


def graph_native_combinatorial_topology(
    data: torch_geometric.data.Data,
    complex_dim: int = 3,
    neighborhoods: list[str] | None = None,
    use_rings: bool = True,
    use_functional_groups: bool = False,
    max_cell_length: int | None = 10,
) -> dict:
    """Construct a native graph/molecule combinatorial complex.

    Rank 0 cells are nodes, rank 1 cells are undirected graph edges, and rank 2
    cells are molecule rings or fallback graph cycles.
    """
    node_count = int(data.x.size(0))
    rank_cells: dict[int, list[tuple[int, ...]]] = {
        0: [(idx,) for idx in range(node_count)],
        1: _undirected_edges(data.edge_index),
        2: [],
    }
    if use_rings:
        rank_cells[2].extend(_ring_cells(data, max_cell_length=max_cell_length))
    if use_functional_groups:
        rank_cells[2].extend(_functional_group_cells(data, max_cell_length=max_cell_length))
    if not rank_cells[2]:
        rank_cells[2].extend(_cycle_cells(data, max_cell_length=max_cell_length))

    rank_cells[2] = sorted(set(rank_cells[2]))
    return native_cc_from_rank_cells(
        data,
        rank_cells=rank_cells,
        complex_dim=complex_dim,
        neighborhoods=neighborhoods,
    )


def _undirected_edges(edge_index: torch.Tensor) -> list[tuple[int, int]]:
    edges = set()
    for src, dst in edge_index.t().tolist():
        if src == dst:
            continue
        edges.add(tuple(sorted((int(src), int(dst)))))
    return sorted(edges)


def _cycle_cells(
    data: torch_geometric.data.Data, max_cell_length: int | None
) -> list[tuple[int, ...]]:
    graph = torch_geometric.utils.to_networkx(data, to_undirected=True)
    cycles = {tuple(sorted(cycle)) for cycle in nx.cycle_basis(graph)}
    if max_cell_length is not None:
        cycles = {cycle for cycle in cycles if len(cycle) <= max_cell_length}
    return sorted(cycles)


def _ring_cells(
    data: torch_geometric.data.Data, max_cell_length: int | None
) -> list[tuple[int, ...]]:
    mol = _get_rdkit_mol(data)
    if mol is None:
        return []
    rings = {tuple(sorted(map(int, ring))) for ring in mol.GetRingInfo().AtomRings()}
    rings = {ring for ring in rings if len(ring) >= 3}
    if max_cell_length is not None:
        rings = {ring for ring in rings if len(ring) <= max_cell_length}
    return sorted(rings)


def _functional_group_cells(
    data: torch_geometric.data.Data, max_cell_length: int | None
) -> list[tuple[int, ...]]:
    mol = _get_rdkit_mol(data)
    if mol is None:
        return []
    try:
        from rdkit import Chem
    except ImportError:
        return []

    smarts = [
        "C(=O)O",
        "[N+](=O)[O-]",
        "[CX3](=O)[C]",
        "[CX3](=O)[OX2H0][#6]",
        "[OD2]([#6])[#6]",
        "[NX3][CX3](=[OX1])[#6]",
        "c1ccccc1",
        "Nc1ccccc1",
        "Oc1ccccc1",
        "[NX3][CX3](=[OX1])[OX2H0]",
    ]
    cells = set()
    for pattern in smarts:
        query = Chem.MolFromSmarts(pattern)
        if query is None:
            continue
        for match in mol.GetSubstructMatches(query):
            if len(match) < 3:
                continue
            if max_cell_length is not None and len(match) > max_cell_length:
                continue
            cells.add(tuple(sorted(map(int, match))))
    return sorted(cells)


def _get_rdkit_mol(data: torch_geometric.data.Data):
    if hasattr(data, "mol"):
        return data.mol
    smiles = getattr(data, "smiles", None)
    if smiles is None:
        return None
    if isinstance(smiles, (list, tuple)):
        smiles = smiles[0]
    try:
        from rdkit import Chem
    except ImportError:
        return None
    return Chem.MolFromSmiles(str(smiles))
