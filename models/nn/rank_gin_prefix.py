import torch
import torch.nn as nn
from torch_geometric.nn import GINConv


def sparse_to_edge_index(matrix, device=None):
    if matrix is None or not isinstance(matrix, torch.Tensor):
        return None
    if matrix.is_sparse or matrix.is_sparse_csr:
        if matrix.is_sparse_csr:
            matrix = matrix.to_sparse_coo()
        matrix = matrix.coalesce()
        edge_index = matrix.indices()[:, matrix.values() != 0]
    else:
        edge_index = matrix.nonzero(as_tuple=False).t().contiguous()
    if edge_index.numel() == 0:
        return edge_index.to(device) if device is not None else edge_index
    keep = edge_index[0] != edge_index[1]
    edge_index = edge_index[:, keep]
    return edge_index.to(device) if device is not None else edge_index


def incidence_rank_adjacency(incidence, rank="lower", device=None):
    if incidence is None or not isinstance(incidence, torch.Tensor):
        return None
    if incidence.is_sparse_csr:
        incidence = incidence.to_sparse_coo()
    incidence = incidence.coalesce() if incidence.is_sparse else incidence
    if rank == "lower":
        matrix = torch.sparse.mm(incidence, incidence.t()) if incidence.is_sparse else incidence @ incidence.t()
    else:
        matrix = torch.sparse.mm(incidence.t(), incidence) if incidence.is_sparse else incidence.t() @ incidence
    return sparse_to_edge_index(matrix, device=device)


class RankGINPrefix(nn.Module):
    def __init__(
        self,
        channels,
        num_layers=1,
        dropout=0.0,
        eps=0.0,
        train_eps=True,
        residual=True,
        use_layernorm=True,
    ):
        super().__init__()
        self.layers = nn.ModuleList(
            [
                GINConv(
                    nn.Sequential(
                        nn.Linear(channels, channels),
                        nn.ReLU(),
                        nn.Linear(channels, channels),
                    ),
                    eps=eps,
                    train_eps=train_eps,
                )
                for _ in range(num_layers)
            ]
        )
        self.norms = nn.ModuleList(
            [nn.LayerNorm(channels) if use_layernorm else nn.Identity() for _ in range(num_layers)]
        )
        self.dropout = nn.Dropout(dropout)
        self.act = nn.ReLU()
        self.residual = residual
        self.gates = nn.Parameter(torch.zeros(num_layers))

    def forward(self, x, edge_index):
        if x is None or x.numel() == 0:
            return x
        if edge_index is None:
            edge_index = x.new_empty((2, 0), dtype=torch.long)
        edge_index = edge_index.to(x.device)
        for gate, gin, norm in zip(self.gates, self.layers, self.norms):
            h = gin(x, edge_index)
            h = self.dropout(self.act(norm(h)))
            x = x + gate * h if self.residual else h
        return x


def validate_gin_ranks(ranks, supported):
    ranks = str(ranks)
    if not ranks or not set(ranks) <= set(supported):
        raise ValueError(f"gin_ranks={ranks!r} is unsupported; supported ranks: {supported}")
    return ranks
