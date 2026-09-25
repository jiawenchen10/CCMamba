import torch
import torch.nn as nn

from models.nn.hypergraph.hypergraphmamba_k import HypergraphMambaK
from models.nn.rank_gin_prefix import RankGINPrefix, incidence_rank_adjacency, validate_gin_ranks


class GINHypergraphMambaK(nn.Module):
    def __init__(
        self,
        in_channels,
        out_channels,
        hidden_dim=128,
        gin_ranks="01",
        gin_layers=1,
        gin_dropout=0.0,
        gin_eps=0.0,
        gin_train_eps=True,
        gin_residual=True,
        **kwargs,
    ):
        super().__init__()
        self.gin_ranks = validate_gin_ranks(gin_ranks, "01")
        self.hyperedge_seed_gate = nn.Parameter(torch.zeros(()))
        self.rank0_gin = RankGINPrefix(
            in_channels, gin_layers, gin_dropout, gin_eps, gin_train_eps, gin_residual
        )
        self.rank1_gin = RankGINPrefix(
            in_channels, gin_layers, gin_dropout, gin_eps, gin_train_eps, gin_residual
        )
        self.hypergraph_mamba_k = HypergraphMambaK(
            in_channels=in_channels,
            out_channels=out_channels,
            hidden_dim=hidden_dim,
            **kwargs,
        )

    def forward(
        self,
        x,
        edge_index,
        x_hyperedge=None,
        edge_attr=None,
        edge_weight=None,
        num_nodes=None,
        num_edges=None,
    ):
        edge_index = self.hypergraph_mamba_k.layers[0]._to_edge_index(edge_index).to(x.device)
        node_idx, hyper_idx = edge_index[0], edge_index[1]
        num_nodes = num_nodes or x.size(0)
        num_edges = num_edges or (int(hyper_idx.max().item()) + 1 if hyper_idx.numel() else 0)

        if "0" in self.gin_ranks:
            incidence = torch.sparse_coo_tensor(
                edge_index,
                x.new_ones(edge_index.size(1)),
                (num_nodes, num_edges),
                device=x.device,
            ).coalesce()
            x = self.rank0_gin(
                x,
                incidence_rank_adjacency(incidence, rank="lower", device=x.device),
            )

        incidence = torch.sparse_coo_tensor(
            torch.stack([node_idx, hyper_idx], dim=0),
            x.new_ones(edge_index.size(1)),
            (num_nodes, num_edges),
            device=x.device,
        ).coalesce()
        x_1 = x_hyperedge
        if x_1 is None and "1" in self.gin_ranks and num_edges > 0:
            x_1 = torch.sparse.mm(incidence.t().coalesce(), x)
        if "1" in self.gin_ranks and x_1 is not None and x_1.numel() > 0:
            x_1 = self.rank1_gin(
                x_1,
                incidence_rank_adjacency(incidence, rank="upper", device=x.device),
            )
        else:
            x_1 = x_hyperedge
        x_0, x_1 = self.hypergraph_mamba_k(
            x,
            edge_index,
            x_hyperedge=x_1 if "1" in self.gin_ranks else None,
            hyperedge_seed_scale=self.hyperedge_seed_gate,
            edge_attr=edge_attr,
            edge_weight=edge_weight,
            num_nodes=num_nodes,
            num_edges=num_edges,
        )
        return x_0, x_1
