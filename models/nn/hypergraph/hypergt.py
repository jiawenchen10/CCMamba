"""HyperGT-style node-edge attention backbone for TopoBench hypergraphs."""

import torch
from torch import nn
from torch.nn import functional as F

from models.nn.hypergraph.incidence_ops import edge_to_node_mean, node_to_edge_mean


class HyperGTLayer(nn.Module):
    """A lightweight node-edge gated interaction layer."""

    def __init__(self, in_channels, hidden_channels, **kwargs):
        super().__init__()
        self.node_linear = nn.Linear(in_channels, hidden_channels)
        self.edge_linear = nn.Linear(in_channels, hidden_channels)
        self.gate = nn.Linear(hidden_channels * 2, hidden_channels)

    def forward(self, x_0, incidence_1):
        x_node = self.node_linear(x_0)
        x_1 = self.edge_linear(node_to_edge_mean(x_0, incidence_1))
        x_msg = edge_to_node_mean(x_1, incidence_1)
        gate = torch.sigmoid(self.gate(torch.cat([x_node, x_msg], dim=-1)))
        x_0 = gate * x_node + (1.0 - gate) * x_msg
        return x_0, x_1


class HyperGT(torch.nn.Module):
    """DHG-Bench HyperGT-compatible backbone with matched dimensions."""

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
            HyperGTLayer(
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


class CEGAT(HyperGT):
    """DHG-Bench CEGAT label mapped to gated node-edge interaction."""


class TFHNN(HyperGT):
    """DHG-Bench TFHNN label mapped to gated node-edge interaction."""
