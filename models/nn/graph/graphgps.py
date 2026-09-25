"""GraphGPS-style graph backbone for TopoBench graph-domain baselines."""

from __future__ import annotations

from typing import Final

import torch
from torch import nn
from torch_geometric.nn import GCNConv
from torch_geometric.utils import to_dense_batch
from torch_scatter import scatter_mean


class GraphGPSLayer(nn.Module):
    """A compact GPS block: local message passing, global attention, and FFN."""

    def __init__(
        self,
        channels: int,
        heads: int = 4,
        dropout: float = 0.0,
        max_attention_nodes: int = 4096,
    ) -> None:
        super().__init__()
        self.max_attention_nodes = max_attention_nodes
        self.local_conv = GCNConv(channels, channels)
        self.attn = nn.MultiheadAttention(
            channels,
            num_heads=heads,
            dropout=dropout,
            batch_first=True,
        )
        self.global_fallback = nn.Sequential(
            nn.Linear(channels, channels),
            nn.Sigmoid(),
        )
        self.ffn = nn.Sequential(
            nn.Linear(channels, channels * 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(channels * 2, channels),
        )
        self.norm_local = nn.LayerNorm(channels)
        self.norm_global = nn.LayerNorm(channels)
        self.norm_ffn = nn.LayerNorm(channels)
        self.dropout = nn.Dropout(dropout)
        self.act = nn.ReLU()

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        batch: torch.Tensor,
        edge_weight: torch.Tensor | None = None,
    ) -> torch.Tensor:
        local = self.local_conv(x, edge_index, edge_weight=edge_weight)
        x = self.norm_local(x + self.dropout(self.act(local)))

        dense_x, mask = to_dense_batch(x, batch)
        if dense_x.size(1) <= self.max_attention_nodes:
            attn_out, _ = self.attn(
                dense_x,
                dense_x,
                dense_x,
                key_padding_mask=~mask,
                need_weights=False,
            )
            global_out = attn_out[mask]
        else:
            graph_context = scatter_mean(x, batch, dim=0)
            gate = self.global_fallback(graph_context[batch])
            global_out = gate * graph_context[batch]

        x = self.norm_global(x + self.dropout(global_out))
        x = self.norm_ffn(x + self.dropout(self.ffn(x)))
        return x


class GraphGPS(nn.Module):
    """GraphGPS baseline with the same forward signature as graph backbones."""

    supports_batch: Final[bool] = True
    supports_edge_attr: Final[bool] = False

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        num_layers: int = 2,
        heads: int = 4,
        dropout: float = 0.0,
        max_attention_nodes: int = 4096,
        **_: object,
    ) -> None:
        super().__init__()
        self.out_channels = out_channels
        self.input_proj = (
            nn.Identity()
            if in_channels == out_channels
            else nn.Linear(in_channels, out_channels)
        )
        self.layers = nn.ModuleList(
            GraphGPSLayer(
                out_channels,
                heads=heads,
                dropout=dropout,
                max_attention_nodes=max_attention_nodes,
            )
            for _ in range(num_layers)
        )

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_weight: torch.Tensor | None = None,
        edge_attr: torch.Tensor | None = None,
        batch: torch.Tensor | None = None,
    ) -> torch.Tensor:
        del edge_attr
        if batch is None:
            batch = x.new_zeros(x.size(0), dtype=torch.long)
        x = self.input_proj(x)
        for layer in self.layers:
            x = layer(x, edge_index, batch=batch, edge_weight=edge_weight)
        return x
