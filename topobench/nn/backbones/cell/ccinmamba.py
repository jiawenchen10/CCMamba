"""
CCIN-Mamba: Convolutional Cell Isomorphism Network with Mamba
Ensures injective neighborhood encoding (like GIN) while leveraging Mamba for sequence-aware neighbor modeling.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from mamba_ssm import Mamba
from typing import Dict, List, Optional


class CCINMambaLayer(nn.Module):
    r"""Isomorphism-preserving Mamba-based GNN layer.

    This layer implements:
        h^{(l+1)}_sigma = \phi_1( h^{(l)}_\sigma ,  \sum_{r\in R(\sigma)} \phi_2( \phi_3(h^{(l)}_\sigma, {h^{(l)}_\tau}_{\tau \in N_r(\sigma)}) ) )

    Where:
        - \phi_3: Mamba encoder over [self; neighbors] sequence (per relation)
        - \phi_2: injective MLP (ensures multiset distinguishability)
        - \phi_1 : injective combination (like GIN: (1+ε)·self + agg → MLP)

    Parameters
    ----------
    in_channels : int
        Input feature dimension.
    out_channels : int
        Output feature dimension.
    num_relations : int, optional
        Number of relation types (default: 1). Used to create relation-specific φ₂ if needed.
    use_shared_phi2 : bool, optional
        If True, share φ₂ across relations (default: True).
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        num_relations: int = 1,
        use_shared_phi2: bool = True,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.num_relations = num_relations
        self.use_shared_phi2 = use_shared_phi2

        # φ₃: Mamba encoder (shared across relations)
        self.mamba = Mamba(
            d_model=in_channels,
            d_state=16,
            d_conv=4,
            expand=2
        )

        # φ₂: injective transform per relation
        if use_shared_phi2:
            self.phi2_mlps = nn.ModuleList([nn.Sequential(
                nn.Linear(in_channels, 2 * in_channels),
                nn.ReLU(),
                nn.Linear(2 * in_channels, in_channels)
            )])

        else:
            self.phi2_mlps = nn.ModuleList([
                nn.Sequential(
                    nn.Linear(in_channels, 2 * in_channels),
                    nn.ReLU(),
                    nn.Linear(2 * in_channels, in_channels)
                ) for _ in range(num_relations)
            ])

        # φ₁: injective combination (like GIN)
        self.phi1_mlp = nn.Sequential(
            nn.Linear(in_channels, 2 * out_channels),
            nn.ReLU(),
            nn.Linear(2 * out_channels, out_channels)
        )

        # Learnable epsilon for self-loop weighting (GIN-style)
        self.eps = nn.Parameter(torch.tensor(0.0))

    def forward(
        self,
        x: torch.Tensor,
        neighbor_lists: Dict[int, List[torch.Tensor]],
        relation_ids: Optional[List[int]] = None,
    ) -> torch.Tensor:
        """
        Forward pass.

        Parameters
        ----------
        x : torch.Tensor
            Node features, shape (N, in_channels)
        neighbor_lists : dict
            Mapping from relation index r to list of neighbor tensors.
            neighbor_lists[r][i] = tensor of shape (k_i, in_channels) for node i.
        relation_ids : list of int, optional
            Which relations to aggregate over. If None, uses all keys in neighbor_lists.

        Returns
        -------
        torch.Tensor
            Updated node features, shape (N, out_channels)
        """
        N, F = x.shape
        device = x.device

        if relation_ids is None:
            relation_ids = list(neighbor_lists.keys())

        # Aggregate over all relations
        total_agg = torch.zeros(N, self.in_channels, device=device)

        for idx, r in enumerate(relation_ids):
            neighbors_per_node = neighbor_lists[r]  # List[(k_i, F)]
            relation_reprs = []

            for i in range(N):
                neighbors = neighbors_per_node[i]  # (k_i, F)
                if neighbors.numel() == 0:
                    # No neighbors: represent as zero vector
                    z_r = torch.zeros(self.in_channels, device=device)
                else:
                    # Build sequence: [self; neighbor_1, ..., neighbor_k]
                    seq = torch.cat([x[i:i+1], neighbors], dim=0)  # (1 + k_i, F)
                    # Add batch dim for Mamba: (1, L, F)
                    seq_batch = seq.unsqueeze(0)
                    # Encode with Mamba
                    encoded = self.mamba(seq_batch)  # (1, L, F)
                    # Take representation of the "center" (first token)
                    z_r = encoded[0, 0, :]  # (F,)
                relation_reprs.append(z_r)

            relation_reprs = torch.stack(relation_reprs)  # (N, F)

            # Apply φ₂ (injective transform)
            phi2_mlp = self.phi2_mlps[0] if self.use_shared_phi2 else self.phi2_mlps[idx]
            transformed = phi2_mlp(relation_reprs)  # (N, F)
            total_agg += transformed

        # φ₁: injective combination (GIN-style)
        combined = (1 + self.eps) * x + total_agg  # (N, F)
        out = self.phi1_mlp(combined)  # (N, out_channels)
        return out


class CCINMamba(nn.Module):
    r"""CCIN-Mamba model with multiple layers.

    Parameters
    ----------
    in_channels : int
        Input feature dimension.
    hidden_channels : int, optional
        Hidden dimension (default: same as in_channels).
    out_channels : int, optional
        Output dimension (default: same as in_channels).
    n_layers : int, optional
        Number of layers (default: 2).
    dropout : float, optional
        Dropout rate (default: 0.0).
    last_act : bool, optional
        Apply ReLU after last layer (default: False).
    num_relations : int, optional
        Number of relation types (default: 1).
    use_shared_phi2 : bool, optional
        Share φ₂ across relations (default: True).
    """

    def __init__(
        self,
        in_channels: int,
        n_layers: int = 2,
        dropout: float = 0.0,
        last_act: bool = False,
        num_relations: int = 1,
        use_shared_phi2: bool = True,
    ):
        super().__init__()
        self.dropout = dropout
        self.last_act = last_act

        layers = []
        for i in range(n_layers):
            F_in = in_channels if i == 0 else in_channels
            F_out = in_channels if i == n_layers - 1 else in_channels

            layers.append(
                CCINMambaLayer(
                    in_channels=F_in,
                    out_channels=F_out,
                    num_relations=num_relations,
                    use_shared_phi2=use_shared_phi2,
                )
            )


        self.layers = nn.ModuleList(layers)

    def forward(
        self,
        x: torch.Tensor,
        neighbor_lists: Dict[int, List[torch.Tensor]],
        relation_ids: Optional[List[int]] = None,
    ) -> torch.Tensor:
        """
        Forward pass.

        Parameters
        ----------
        x : torch.Tensor
            Node features, shape (N, in_channels)
        neighbor_lists : dict
            See CCINMambaLayer.forward
        relation_ids : list, optional
            Relations to use (default: all in neighbor_lists)

        Returns
        -------
        torch.Tensor
            Output features, shape (N, out_channels)
        """
        for i, layer in enumerate(self.layers):
            x = F.dropout(x, p=self.dropout, training=self.training)
            x = layer(x, neighbor_lists, relation_ids)
            if i < len(self.layers) - 1 or self.last_act:
                x = F.relu(x)
        return x