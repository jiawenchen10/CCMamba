import torch
import torch.nn as nn

from models.nn.cell.ccmamba_k import CCMambaK
from models.nn.rank_gin_prefix import RankGINPrefix, sparse_to_edge_index, validate_gin_ranks


class GINCCMambaK(nn.Module):
    def __init__(
        self,
        in_channels,
        gin_ranks="1",
        gin_layers=1,
        gin_dropout=0.0,
        gin_eps=0.0,
        gin_train_eps=True,
        gin_residual=True,
        **kwargs,
    ):
        super().__init__()
        self.gin_ranks = validate_gin_ranks(gin_ranks, "01")
        self.rank0_to_rank1_gate = nn.Parameter(torch.zeros(()))
        self.rank0_gin = RankGINPrefix(
            in_channels, gin_layers, gin_dropout, gin_eps, gin_train_eps, gin_residual
        )
        self.rank1_gin = RankGINPrefix(
            in_channels, gin_layers, gin_dropout, gin_eps, gin_train_eps, gin_residual
        )
        self.ccmamba_k = CCMambaK(in_channels=in_channels, **kwargs)

    def forward(
        self,
        x_0=None,
        x_1=None,
        adjacency_0=None,
        incidence_1=None,
        down_laplacian_1=None,
        up_laplacian_1=None,
    ):
        if x_1 is None:
            x_1 = x_0
            x_0 = None
        if x_0 is not None and "0" in self.gin_ranks:
            x_0 = self.rank0_gin(
                x_0,
                sparse_to_edge_index(adjacency_0, device=x_0.device),
            )
        if x_0 is not None and x_1 is not None and "0" in self.gin_ranks and isinstance(incidence_1, torch.Tensor):
            incidence_1 = incidence_1.to(x_1.device)
            if incidence_1.is_sparse_csr:
                incidence_1 = incidence_1.to_sparse_coo()
            if incidence_1.is_sparse:
                x_1 = x_1 + self.rank0_to_rank1_gate * torch.sparse.mm(incidence_1.t().coalesce(), x_0)
            else:
                x_1 = x_1 + self.rank0_to_rank1_gate * (incidence_1.t() @ x_0)
        if "1" in self.gin_ranks:
            x_1 = self.rank1_gin(
                x_1,
                sparse_to_edge_index(down_laplacian_1, device=x_1.device),
            )
        return self.ccmamba_k(x_1, Ld=down_laplacian_1, Lu=up_laplacian_1)
