"""Ablation-only graph feature encoder.

This encoder is intentionally separate from the standard TopoBench encoders.
It keeps graph-domain ablations robust on native TUDataset inputs where x_0 is
not materialized or the configured num_features differs from the stored x.
"""

import torch
import torch_geometric
from torch_geometric.nn.norm import GraphNorm
from torch_geometric.utils import degree

from topobench.nn.encoders.base import AbstractFeatureEncoder


class GraphAblationFeatureEncoder(AbstractFeatureEncoder):
    def __init__(
        self,
        in_channels=None,
        out_channels=64,
        proj_dropout=0.0,
        max_in_channels=256,
        **kwargs,
    ):
        super().__init__()
        self.max_in_channels = max_in_channels
        self.in_channels = [max_in_channels]
        self.out_channels = out_channels
        self.dimensions = range(1)
        self.encoder_0 = PaddedBaseEncoder(max_in_channels, out_channels, dropout=proj_dropout)

    @staticmethod
    def _node_features(data):
        x = getattr(data, "x_0", None)
        if x is None:
            x = getattr(data, "x", None)
        if x is not None:
            return x.float()

        edge_index = getattr(data, "edge_index")
        num_nodes = int(getattr(data, "num_nodes"))
        deg = degree(edge_index[0], num_nodes=num_nodes, dtype=torch.float32)
        return deg.view(-1, 1)

    @staticmethod
    def _node_batch(data, x):
        batch = getattr(data, "batch_0", None)
        if batch is None:
            batch = getattr(data, "batch", None)
        if batch is None:
            batch = x.new_zeros((x.size(0),), dtype=torch.long)
        return batch

    def forward(self, data: torch_geometric.data.Data) -> torch_geometric.data.Data:
        x = self._node_features(data)
        x = self._fit_channels(x)
        batch = self._node_batch(data, x)
        data.x_0 = self.encoder_0(x, batch)
        if not hasattr(data, "batch_0") or getattr(data, "batch_0", None) is None:
            data.batch_0 = batch
        return data

    def _fit_channels(self, x):
        channels = x.size(-1)
        if channels == self.max_in_channels:
            return x
        if channels > self.max_in_channels:
            return x[:, : self.max_in_channels]
        pad = x.new_zeros((x.size(0), self.max_in_channels - channels))
        return torch.cat([x, pad], dim=-1)


class PaddedBaseEncoder(torch.nn.Module):
    def __init__(self, in_channels, out_channels, dropout=0.0):
        super().__init__()
        self.linear1 = torch.nn.Linear(in_channels, out_channels)
        self.linear2 = torch.nn.Linear(out_channels, out_channels)
        self.relu = torch.nn.ReLU()
        self.norm = GraphNorm(out_channels)
        self.dropout = torch.nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, batch: torch.Tensor) -> torch.Tensor:
        x = self.linear1(x)
        x = self.norm(x, batch=batch) if batch.shape[0] > 0 else self.norm(x)
        x = self.dropout(self.relu(x))
        return self.linear2(x)
