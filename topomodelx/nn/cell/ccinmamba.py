"""
CCIN-Mamba: Convolutional Cell Isomorphism Network with Mamba
Ensures injective neighborhood encoding (like GIN) while leveraging Mamba for sequence-aware neighbor modeling.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from mamba_ssm import Mamba
from typing import Dict, List, Optional

from typing import Dict, List
import torch

@torch.no_grad()
def sparse_adj_to_neighbor_lists(
    x: torch.Tensor,
    A: torch.Tensor,  # sparse_coo adjacency, shape (N, N)
) -> Dict[int, List[torch.Tensor]]:
    """
    Convert sparse COO adjacency A into neighbor_lists dict for CCIN-Mamba.
    Returns: {0: per_node_list}, where per_node_list[i] is (k_i, F) dense tensor.
    """
    assert A.is_sparse, "A must be a sparse COO/CSR tensor"
    A = A.coalesce()
    edge_index = A.indices()  # (2, M) on CUDA is OK

    src = edge_index[0]  # neighbors
    dst = edge_index[1]  # centers

    N, F = x.shape

    # Sort edges by dst to build per-node slices in O(M log M) + O(N)
    perm = torch.argsort(dst)
    dst = dst[perm]
    src = src[perm]

    per_node: List[torch.Tensor] = []
    ptr = 0
    M = dst.numel()

    for i in range(N):
        start = ptr
        # pointer-walk; NO sparse indexing here
        while ptr < M and int(dst[ptr].item()) == i:
            ptr += 1
        if ptr == start:
            per_node.append(x.new_zeros((0, F)))
        else:
            per_node.append(x[src[start:ptr]])  # dense gather is OK

    return {0: per_node}



class BiMamba(nn.Module):
    """
    Bidirectional Mamba on node-sequence dimension.
    x: (B, N, F)
    """
    def __init__(self, d_model, d_state=16, d_conv=4, expand=2, share_params=True):
        super().__init__()
        self.share_params = share_params

        self.mamba_fwd = Mamba(d_model=d_model, d_state=d_state, d_conv=d_conv, expand=expand)
        self.mamba_bwd = self.mamba_fwd if share_params else Mamba(
            d_model=d_model, d_state=d_state, d_conv=d_conv, expand=expand
        )

        self.proj = nn.Linear(2 * d_model, d_model)

    def forward(self, x):
        y_fwd = self.mamba_fwd(x)  # (B, N, F)

        x_rev = torch.flip(x, dims=[1])
        y_bwd = self.mamba_bwd(x_rev)
        y_bwd = torch.flip(y_bwd, dims=[1])

        y = torch.cat([y_fwd, y_bwd], dim=-1)  # (B, N, 2F)
        return self.proj(y)                    # (B, N, F)

class BiMambaGNNLayer(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        dropout: float = 0.1,
        d_state: int = 16,
        d_conv: int = 4,
        mamba_expand: int = 2,
        bimamba_share_params: bool = True,
        **kwargs,
    ):
        super().__init__()
        F = in_channels

        # norms
        self.norm_self = nn.LayerNorm(F)
        self.norm_seq = nn.LayerNorm(F)

        # local branch (GIN-like)
        self.phi2 = nn.Sequential(
            nn.Linear(F, 2 * F),
            nn.GELU(),
            nn.Linear(2 * F, F),
        )

        # bidirectional global branch
        self.bimamba = BiMamba(
            d_model=F,
            d_state=d_state,
            d_conv=d_conv,
            expand=mamba_expand,
            share_params=bimamba_share_params,
        )

        # channel-wise gate: (N, F)
        self.gate = nn.Sequential(
            nn.Linear(2 * F, F),
            nn.Sigmoid(),
        )

        # output transform
        self.phi1 = nn.Sequential(
            nn.Linear(F, 2 * out_channels),
            nn.GELU(),
            nn.Linear(2 * out_channels, out_channels),
        )

        self.eps = nn.Parameter(torch.tensor(0.0))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, adj: torch.Tensor, relation_ids=None) -> torch.Tensor:
        if not (torch.is_tensor(adj) and adj.is_sparse):
            raise TypeError("Expect sparse adjacency tensor (N x N) as adj.")
        A = adj.coalesce()

        N, F = x.shape
        assert A.size(0) == N and A.size(1) == N

        # 1) norm
        x_norm = self.norm_self(x)

        # 2) local: degree-normalized sparse mm
        deg = torch.sparse.sum(A, dim=1).to_dense().clamp_min(1.0)  # (N,)
        deg_inv = (1.0 / deg).unsqueeze(-1)                         # (N,1)

        agg = torch.sparse.mm(A, x_norm) * deg_inv                  # mean aggregator
        local = self.phi2(agg)                                      # (N,F)

        # 3) global: bidirectional mamba on node dimension
        seq = self.norm_seq(x_norm).unsqueeze(0)                    # (1,N,F)
        global_ = self.bimamba(seq)[0]                              # (N,F)

        # 4) fuse with channel-wise gate
        gate_in = torch.cat([local, global_], dim=-1)               # (N,2F)
        g = self.gate(gate_in)                                      # (N,F)
        z = g * local + (1.0 - g) * global_                         # (N,F)

        # 5) residual + output
        h = (1.0 + self.eps) * x_norm + z
        out = self.dropout(self.phi1(h))

        return x + out if out.shape == x.shape else out









class CCINMamba(nn.Module):
    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        out_channels: int,
        num_layers: int = 3,
        dropout: float = 0.1,
        d_state: int = 16,
        d_conv: int = 4,
        mamba_expand: int = 2,
        bimamba_share_params: bool = True,
        **kwargs,
    ):
        super().__init__()

        self.input_proj = nn.Linear(in_channels, hidden_channels)

        self.layers = nn.ModuleList([
            BiMambaGNNLayer(
                in_channels=hidden_channels,
                out_channels=hidden_channels,
                dropout=dropout,
                d_state=d_state,
                d_conv=d_conv,
                mamba_expand=mamba_expand,
                bimamba_share_params=bimamba_share_params,
                **kwargs,
            )
            for _ in range(num_layers)
        ])

        self.dropout = nn.Dropout(dropout)
        self.output_proj = nn.Linear(hidden_channels, out_channels)

    def forward(self, x: torch.Tensor, adj: torch.Tensor, relation_ids=None) -> torch.Tensor:
        h = self.input_proj(x)
        for layer in self.layers:
            h = layer(h, adj, relation_ids=relation_ids)
        h = self.dropout(h)
        return self.output_proj(h)
