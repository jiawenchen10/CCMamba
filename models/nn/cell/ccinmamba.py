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


# class CCINMambaLayer(nn.Module):
#     r"""Isomorphism-preserving Mamba-based GNN layer.

#     This layer implements:
#         h^{(l+1)}_sigma = \phi_1( h^{(l)}_\sigma ,  \sum_{r\in R(\sigma)} \phi_2( \phi_3(h^{(l)}_\sigma, {h^{(l)}_\tau}_{\tau \in N_r(\sigma)}) ) )

#     Where:
#         - \phi_3: Mamba encoder over [self; neighbors] sequence (per relation)
#         - \phi_2: injective MLP (ensures multiset distinguishability)
#         - \phi_1 : injective combination (like GIN: (1+ε)·self + agg → MLP)

#     Parameters
#     ----------
#     in_channels : int
#         Input feature dimension.
#     out_channels : int
#         Output feature dimension.
#     num_relations : int, optional
#         Number of relation types (default: 1). Used to create relation-specific φ₂ if needed.
#     use_shared_phi2 : bool, optional
#         If True, share φ₂ across relations (default: True).
#     """

#     def __init__(
#         self,
#         in_channels: int,
#         out_channels: int,
#         num_relations: int = 1,
#         use_shared_phi2: bool = True,
#     ):
#         super().__init__()
#         self.in_channels = in_channels
#         self.out_channels = out_channels
#         self.num_relations = num_relations
#         self.use_shared_phi2 = use_shared_phi2

#         # φ₃: Mamba encoder (shared across relations)
#         self.mamba = Mamba(
#             d_model=in_channels,
#             d_state=16,
#             d_conv=4,
#             expand=2
#         )

#         # φ₂: injective transform per relation
#         if use_shared_phi2:
#             self.phi2_mlps = nn.ModuleList([nn.Sequential(
#                 nn.Linear(in_channels, 2 * in_channels),
#                 nn.ReLU(),
#                 nn.Linear(2 * in_channels, in_channels)
#             )])

#         else:
#             self.phi2_mlps = nn.ModuleList([
#                 nn.Sequential(
#                     nn.Linear(in_channels, 2 * in_channels),
#                     nn.ReLU(),
#                     nn.Linear(2 * in_channels, in_channels)
#                 ) for _ in range(num_relations)
#             ])

#         # φ₁: injective combination (like GIN)
#         self.phi1_mlp = nn.Sequential(
#             nn.Linear(in_channels, 2 * out_channels),
#             nn.ReLU(),
#             nn.Linear(2 * out_channels, out_channels)
#         )

#         # Learnable epsilon for self-loop weighting (GIN-style)
#         self.eps = nn.Parameter(torch.tensor(0.0))

#     def forward(
#         self,
#         x: torch.Tensor,
#         neighbor_lists: Dict[int, List[torch.Tensor]],
#         relation_ids: Optional[List[int]] = None,
#     ) -> torch.Tensor:
#         """
#         Forward pass (safe version).

#         Parameters
#         ----------
#         x : torch.Tensor
#             Node features, shape (N, in_channels)
#         neighbor_lists : dict
#             neighbor_lists[r][i] = (k_i, in_channels)
#         relation_ids : list of int or Tensor, optional

#         Returns
#         -------
#         torch.Tensor
#             Updated node features, shape (N, out_channels)
#         """
#         N, F = x.shape
#         device = x.device

#         # --------------------------------------------------
#         # 1. Normalize relation ids (CRITICAL FIX)
#         # --------------------------------------------------
#         if relation_ids is None:
#             relation_ids = list(neighbor_lists.keys())
#         else:
#             norm_relation_ids = []
#             for r in relation_ids:
#                 if isinstance(r, torch.Tensor):
#                     # handle CUDA / SparseCUDA safely
#                     norm_relation_ids.append(int(r.item()))
#                 else:
#                     norm_relation_ids.append(int(r))
#             relation_ids = norm_relation_ids

#         # --------------------------------------------------
#         # 2. Aggregate over relations
#         # --------------------------------------------------
#         total_agg = x.new_zeros(N, self.in_channels)

#         for rel_idx, r in enumerate(relation_ids):
#             if r not in neighbor_lists:
#                 continue  # robust to missing relations

#             neighbors_per_node = neighbor_lists[r]  # List[(k_i, F)]
#             relation_reprs = []

#             # --------------------------------------------------
#             # 3. Node-wise Mamba encoding
#             # --------------------------------------------------
#             for i in range(N):
#                 neighbors = neighbors_per_node[i]

#                 if neighbors is None or neighbors.numel() == 0:
#                     z_r = x.new_zeros(self.in_channels)
#                 else:
#                     # [self; neighbors] sequence
#                     seq = torch.cat(
#                         (x[i].unsqueeze(0), neighbors),
#                         dim=0
#                     )  # (1 + k_i, F)

#                     # Mamba expects (B, L, F)
#                     encoded = self.mamba(seq.unsqueeze(0))

#                     # take center token
#                     z_r = encoded[0, 0]

#                 relation_reprs.append(z_r)

#             relation_reprs = torch.stack(relation_reprs, dim=0)  # (N, F)

#             # --------------------------------------------------
#             # 4. φ₂ injective transform (relation-wise)
#             # --------------------------------------------------
#             if self.use_shared_phi2:
#                 phi2 = self.phi2_mlps[0]
#             else:
#                 phi2 = self.phi2_mlps[rel_idx]

#             total_agg += phi2(relation_reprs)

#         # --------------------------------------------------
#         # 5. φ₁ injective combination (GIN-style)
#         # --------------------------------------------------
#         combined = (1.0 + self.eps) * x + total_agg
#         out = self.phi1_mlp(combined)

#         return out


import torch
import torch.nn as nn
from mamba_ssm import Mamba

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
