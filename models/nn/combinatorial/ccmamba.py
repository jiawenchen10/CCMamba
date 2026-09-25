import torch
import torch.nn as nn
from mamba_ssm import Mamba
from torch_scatter import scatter_add


class GraphMambaLayer(nn.Module):
    """
    Drop-in replacement for a GNN layer:
    forward(x, edge_index) -> updated x
    """

    def __init__(
        self,
        in_channels,
        hidden_channels,
        d_state=16,
        expand=2,
        dropout=0.0,
    ):
        super().__init__()

        self.in_channels = in_channels
        self.hidden_channels = hidden_channels

        self.lin_in = nn.Linear(in_channels, hidden_channels)

        self.mamba = Mamba(
            d_model=hidden_channels,
            d_state=d_state,
            expand=expand,
        )

        self.lin_out = nn.Linear(hidden_channels, hidden_channels)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, edge_index):
        """
        x: [N, F]
        edge_index: [2, E]
        """
        if x.size(0) <= 1:
            return x

        row, col = edge_index

        # ====== 1. 邻居聚合（message passing）======
        msg = scatter_add(x[col], row, dim=0, dim_size=x.size(0))

        # ====== 2. Mamba 更新（sequence over nodes）======
        h = self.lin_in(msg).unsqueeze(0)     # [1, N, d]
        h = self.mamba(h).squeeze(0)          # [N, d]

        h = self.lin_out(h)
        h = self.dropout(h)

        return h




