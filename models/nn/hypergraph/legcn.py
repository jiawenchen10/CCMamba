"""LEGCN backbone integrated with TopoBench hypergraph tensors."""

import torch
from torch import nn
from torch.nn import functional as F

from models.nn.hypergraph.incidence_ops import edge_to_node_mean, node_to_edge_mean


class LEGCNLayer(nn.Module):
    """Local edge-aware node-edge-node update."""

    def __init__(self, in_channels, hidden_channels, **kwargs):
        super().__init__()
        self.edge_linear = nn.Linear(in_channels, hidden_channels)
        self.node_linear = nn.Linear(in_channels + hidden_channels, hidden_channels)

    def forward(self, x_0, incidence_1):
        x_1 = F.relu(self.edge_linear(node_to_edge_mean(x_0, incidence_1)))
        x_msg = edge_to_node_mean(x_1, incidence_1)
        x_0 = self.node_linear(torch.cat([x_0, x_msg], dim=-1))
        return x_0, x_1


class LEGCN(torch.nn.Module):
    """DHG-Bench LEGCN baseline using TopoBench's incidence matrix."""

    def __init__(
        self,
        in_channels,
        hidden_channels,
        n_layers=2,
        input_drop=0.0,
        layer_drop=0.0,
        **kwargs,
    ):
        super().__init__()
        self.input_drop = nn.Dropout(input_drop)
        self.layer_drop = nn.Dropout(layer_drop)
        self.layers = nn.ModuleList(
            LEGCNLayer(
                in_channels=in_channels if i == 0 else hidden_channels,
                hidden_channels=hidden_channels,
            )
            for i in range(n_layers)
        )

    def forward(self, x_0, incidence_1):
        x_0 = self.input_drop(x_0)
        x_1 = None
        for i, layer in enumerate(self.layers):
            x_0, x_1 = layer(x_0, incidence_1)
            if i + 1 < len(self.layers):
                x_0 = self.layer_drop(F.relu(x_0))
        return x_0, x_1


class PlainUnigencoder(LEGCN):
    """DHG-Bench PlainUnigencoder label using local node-edge updates."""


class HJRL(LEGCN):
    """DHG-Bench HJRL label using local node-edge updates."""


class TMPHN(LEGCN):
    """DHG-Bench TMPHN label using local node-edge updates."""
