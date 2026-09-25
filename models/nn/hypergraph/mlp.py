"""MLP baselines with the hypergraph model output contract."""

import torch
from torch import nn
from torch.nn import functional as F

from models.nn.hypergraph.incidence_ops import node_to_edge_mean


class MLP(torch.nn.Module):
    """DHG-Bench MLP baseline adapted for TopoBench readouts."""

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
            nn.Linear(in_channels if i == 0 else hidden_channels, hidden_channels)
            for i in range(n_layers)
        )

    def forward(self, x_0, incidence_1):
        x_0 = self.input_drop(x_0)
        for i, layer in enumerate(self.layers):
            x_0 = layer(x_0)
            if i + 1 < len(self.layers):
                x_0 = self.layer_drop(F.relu(x_0))
        x_1 = node_to_edge_mean(x_0, incidence_1)
        return x_0, x_1


class PlainMLP(MLP):
    """Alias used by DHG-Bench."""

