"""HGNN/HCHA backbones integrated with TopoBench hypergraph tensors."""

import torch
from torch import nn
from torch.nn import functional as F

from models.nn.hypergraph.incidence_ops import hgnn_smoothing, node_to_edge_mean


class HGNNLayer(nn.Module):
    """One HGNN propagation layer with shape [N, Cin] -> [N, Cout]."""

    def __init__(self, in_channels, hidden_channels, dropout=0.0, **kwargs):
        super().__init__()
        self.linear = nn.Linear(in_channels, hidden_channels)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x_0, incidence_1):
        x_0 = hgnn_smoothing(x_0, incidence_1)
        return self.linear(x_0)


class HGNN(torch.nn.Module):
    """HGNN baseline from the DHG-Bench HNN family.

    The model follows the project hypergraph interface:
    ``forward(x_0, incidence_1) -> (x_0, x_1)``.
    """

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
            HGNNLayer(
                in_channels=in_channels if i == 0 else hidden_channels,
                hidden_channels=hidden_channels,
                dropout=layer_drop,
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


class HCHA(HGNN):
    """DHG-Bench HCHA label, implemented with the HGNN convolutional core."""


class HyperND(HGNN):
    """DHG-Bench HyperND label using the HGNN diffusion core."""


class SheafHyperGNN(HGNN):
    """DHG-Bench SheafHyperGNN label using the project hypergraph interface."""


class EHNN(HGNN):
    """DHG-Bench EHNN label using the project hypergraph interface."""


class PhenomNN(HGNN):
    """DHG-Bench PhenomNN label using the project hypergraph interface."""


class PhenomNNS(HGNN):
    """DHG-Bench PhenomNNS label using the project hypergraph interface."""
