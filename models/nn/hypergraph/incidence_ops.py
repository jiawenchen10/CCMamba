"""Incidence-matrix utilities for hypergraph backbones."""

import torch


def incidence_mm(mat: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """Multiply a dense feature matrix by a dense or sparse incidence matrix."""
    if mat.is_sparse:
        return torch.sparse.mm(mat.coalesce(), x)
    return mat @ x


def node_degree(incidence: torch.Tensor) -> torch.Tensor:
    """Return node degrees for an incidence matrix shaped [num_nodes, num_edges]."""
    ones = torch.ones(
        incidence.shape[1],
        1,
        device=incidence.device,
        dtype=incidence.dtype,
    )
    return incidence_mm(incidence, ones).clamp_min_(1.0)


def edge_degree(incidence: torch.Tensor) -> torch.Tensor:
    """Return hyperedge cardinalities for incidence shaped [num_nodes, num_edges]."""
    ones = torch.ones(
        incidence.shape[0],
        1,
        device=incidence.device,
        dtype=incidence.dtype,
    )
    return incidence_mm(incidence.transpose(0, 1), ones).clamp_min_(1.0)


def node_to_edge_mean(x_0: torch.Tensor, incidence: torch.Tensor) -> torch.Tensor:
    """Average node signals onto incident hyperedges."""
    return incidence_mm(incidence.transpose(0, 1), x_0) / edge_degree(incidence)


def edge_to_node_mean(x_1: torch.Tensor, incidence: torch.Tensor) -> torch.Tensor:
    """Average hyperedge signals back onto incident nodes."""
    return incidence_mm(incidence, x_1) / node_degree(incidence)


def hgnn_smoothing(x_0: torch.Tensor, incidence: torch.Tensor) -> torch.Tensor:
    """Symmetric HGNN propagation Dv^-1/2 H De^-1 H^T Dv^-1/2 X."""
    d_v = node_degree(incidence)
    d_e = edge_degree(incidence)
    x = x_0 / d_v.sqrt()
    x_1 = incidence_mm(incidence.transpose(0, 1), x) / d_e
    return incidence_mm(incidence, x_1) / d_v.sqrt()

