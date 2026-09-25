"""HyperGCN-style clique-expansion backbone for TopoBench hypergraphs."""

import torch
from torch import nn
from torch.nn import functional as F

from models.nn.hypergraph.incidence_ops import (
    edge_to_node_mean,
    node_degree,
    node_to_edge_mean,
)


class HyperGCNLayer(nn.Module):
    """One clique-expansion hypergraph convolution layer."""

    def __init__(self, in_channels, hidden_channels, **kwargs):
        super().__init__()
        self.linear = nn.Linear(in_channels, hidden_channels)

    def forward(self, x_0, incidence_1):
        x_1 = node_to_edge_mean(x_0, incidence_1)
        x_msg = edge_to_node_mean(x_1, incidence_1)
        degree = node_degree(incidence_1)
        x_0 = (x_msg + x_0) / (degree + 1.0).sqrt()
        return self.linear(x_0)


class HyperGCN(torch.nn.Module):
    """DHG-Bench HyperGCN baseline adapted to incidence matrices."""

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
            HyperGCNLayer(
                in_channels=in_channels if i == 0 else hidden_channels,
                hidden_channels=hidden_channels,
            )
            for i in range(n_layers)
        )

    def forward(self, x_0, incidence_1):
        x_0 = self.input_drop(x_0)
        for i, layer in enumerate(self.layers):
            x_0 = layer(x_0, incidence_1)
            if i + 1 < len(self.layers):
                x_0 = self.layer_drop(F.relu(x_0))
        x_1 = node_to_edge_mean(x_0, incidence_1)
        return x_0, x_1


class CEGCN(HyperGCN):
    """DHG-Bench CEGCN label mapped to clique-expansion propagation."""


class DPHGNN(HyperGCN):
    """DHG-Bench DPHGNN label mapped to clique-expansion propagation."""
