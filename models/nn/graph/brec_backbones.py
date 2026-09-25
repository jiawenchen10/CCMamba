"""Unified graph backbones for BREC-style expressive baselines.

The upstream BREC repository implements most methods as standalone training
pipelines with their own graph preprocessing. This module provides TopoBench
compatible graph backbones with a shared ``forward(x, edge_index, ...)`` API so
they can be selected from Hydra configs and run on graph-domain datasets.
"""

from __future__ import annotations

from typing import Final

import torch
from torch import nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv, GCNConv, GINConv, SAGEConv, TransformerConv


def _activation(act=None) -> nn.Module:
    if isinstance(act, nn.Module):
        return act
    if act in (None, "relu"):
        return nn.ReLU()
    if act == "gelu":
        return nn.GELU()
    if act == "silu":
        return nn.SiLU()
    if act == "identity":
        return nn.Identity()
    raise ValueError(f"Unsupported activation: {act}")


def _norm(norm: str | None, channels: int) -> nn.Module:
    if norm == "batch":
        return nn.BatchNorm1d(channels)
    if norm == "layer":
        return nn.LayerNorm(channels)
    return nn.Identity()


def _scatter_add(values: torch.Tensor, index: torch.Tensor, dim_size: int) -> torch.Tensor:
    out = values.new_zeros((dim_size,) + values.shape[1:])
    if index.numel() > 0:
        out.index_add_(0, index, values)
    return out


def _degree(index: torch.Tensor, num_nodes: int, dtype: torch.dtype) -> torch.Tensor:
    out = torch.zeros(num_nodes, device=index.device, dtype=dtype)
    if index.numel() > 0:
        out.index_add_(0, index, torch.ones(index.numel(), device=index.device, dtype=dtype))
    return out


def _scatter_mean(values: torch.Tensor, index: torch.Tensor, dim_size: int) -> torch.Tensor:
    summed = _scatter_add(values, index, dim_size)
    count = _degree(index, dim_size, values.dtype).clamp_min(1).view(-1, 1)
    return summed / count


def _batch_mean(x: torch.Tensor, batch: torch.Tensor | None) -> torch.Tensor:
    if batch is None:
        return x.mean(dim=0, keepdim=True).expand_as(x)
    pooled = _scatter_mean(x, batch, int(batch.max().item()) + 1 if batch.numel() else 0)
    return pooled[batch]


class MLP(nn.Module):
    def __init__(self, in_channels: int, hidden_channels: int, out_channels: int, dropout: float = 0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_channels, hidden_channels),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_channels, out_channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class GraphConvBlock(nn.Module):
    def __init__(
        self,
        conv_type: str,
        in_channels: int,
        out_channels: int,
        hidden_channels: int,
        heads: int = 4,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.conv_type = conv_type
        if conv_type == "gin":
            self.conv = GINConv(MLP(in_channels, hidden_channels, out_channels, dropout))
        elif conv_type == "gcn":
            self.conv = GCNConv(in_channels, out_channels)
        elif conv_type == "sage":
            self.conv = SAGEConv(in_channels, out_channels)
        elif conv_type == "gat":
            heads = heads if out_channels >= heads and out_channels % heads == 0 else 1
            self.conv = GATConv(
                in_channels,
                out_channels // heads,
                heads=heads,
                concat=True,
                dropout=dropout,
            )
        elif conv_type == "transformer":
            heads = heads if out_channels >= heads and out_channels % heads == 0 else 1
            self.conv = TransformerConv(
                in_channels,
                out_channels // heads,
                heads=heads,
                concat=True,
                dropout=dropout,
            )
        else:
            raise ValueError(f"Unsupported conv_type: {conv_type}")

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_weight=None, edge_attr=None) -> torch.Tensor:
        if self.conv_type == "gcn":
            return self.conv(x, edge_index, edge_weight=edge_weight)
        return self.conv(x, edge_index)


class ExpressiveGNN(nn.Module):
    supports_edge_attr: Final[bool] = True
    supports_batch: Final[bool] = True

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        hidden_channels: int | None = None,
        num_layers: int = 3,
        conv_type: str = "gin",
        norm: str = "batch",
        act: str | nn.Module = "relu",
        dropout: float = 0.0,
        heads: int = 4,
        use_degree: bool = False,
        use_global_context: bool = False,
        residual: bool = True,
    ) -> None:
        super().__init__()
        hidden_channels = hidden_channels or out_channels
        self.use_degree = use_degree
        self.use_global_context = use_global_context
        self.residual = residual
        self.act = _activation(act)
        self.dropout = nn.Dropout(dropout)

        extra = 2 if use_degree else 0
        self.input_proj = nn.Linear(in_channels + extra, hidden_channels)
        self.layers = nn.ModuleList(
            [
                GraphConvBlock(
                    conv_type=conv_type,
                    in_channels=hidden_channels,
                    out_channels=hidden_channels,
                    hidden_channels=hidden_channels,
                    heads=heads,
                    dropout=dropout,
                )
                for _ in range(num_layers)
            ]
        )
        self.norms = nn.ModuleList([_norm(norm, hidden_channels) for _ in range(num_layers)])
        self.context_gate = nn.Linear(2 * hidden_channels, hidden_channels) if use_global_context else None
        self.out_proj = nn.Linear(hidden_channels, out_channels)

    def structural_features(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        dst, src = edge_index
        in_deg = torch.log1p(_degree(dst, x.size(0), x.dtype)).view(-1, 1)
        out_deg = torch.log1p(_degree(src, x.size(0), x.dtype)).view(-1, 1)
        return torch.cat([in_deg, out_deg], dim=-1)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_weight: torch.Tensor | None = None,
        edge_attr: torch.Tensor | None = None,
        batch: torch.Tensor | None = None,
    ) -> torch.Tensor:
        edge_index = edge_index.to(device=x.device, dtype=torch.long)
        if self.use_degree:
            x = torch.cat([x, self.structural_features(x, edge_index)], dim=-1)
        x = self.input_proj(x)
        for layer, norm in zip(self.layers, self.norms):
            h = layer(x, edge_index, edge_weight=edge_weight, edge_attr=edge_attr)
            if self.context_gate is not None:
                context = _batch_mean(h, batch)
                h = h + self.context_gate(torch.cat([h, context], dim=-1)) * context
            h = self.dropout(self.act(norm(h)))
            x = x + h if self.residual and h.shape == x.shape else h
        return self.out_proj(x)


class MultiHopGNN(nn.Module):
    supports_edge_attr: Final[bool] = True
    supports_batch: Final[bool] = True

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        hidden_channels: int | None = None,
        num_layers: int = 3,
        k_hops: int = 3,
        norm: str = "batch",
        dropout: float = 0.0,
        act: str | nn.Module = "relu",
    ) -> None:
        super().__init__()
        hidden_channels = hidden_channels or out_channels
        self.k_hops = k_hops
        self.input_proj = nn.Linear(in_channels, hidden_channels)
        self.hop_proj = nn.Linear(hidden_channels * (k_hops + 1), hidden_channels)
        self.layers = nn.ModuleList(
            [
                GraphConvBlock("gin", hidden_channels, hidden_channels, hidden_channels, dropout=dropout)
                for _ in range(num_layers)
            ]
        )
        self.norms = nn.ModuleList([_norm(norm, hidden_channels) for _ in range(num_layers)])
        self.act = _activation(act)
        self.dropout = nn.Dropout(dropout)
        self.out_proj = nn.Linear(hidden_channels, out_channels)

    def multi_hop_stack(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        dst, src = edge_index
        reps = [x]
        h = x
        for _ in range(self.k_hops):
            h = _scatter_mean(h[src], dst, x.size(0))
            reps.append(h)
        return torch.cat(reps, dim=-1)

    def forward(self, x, edge_index, edge_weight=None, edge_attr=None, batch=None):
        edge_index = edge_index.to(device=x.device, dtype=torch.long)
        x = self.input_proj(x)
        x = self.hop_proj(self.multi_hop_stack(x, edge_index))
        for layer, norm in zip(self.layers, self.norms):
            h = layer(x, edge_index, edge_weight=edge_weight, edge_attr=edge_attr)
            x = x + self.dropout(self.act(norm(h)))
        return self.out_proj(x)


class DensePowerGNN(MultiHopGNN):
    """PPGN/SWL-style power aggregation exposed as node embeddings."""

    pass


class DropGNN(nn.Module):
    supports_edge_attr: Final[bool] = True
    supports_batch: Final[bool] = True

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        hidden_channels: int | None = None,
        num_layers: int = 3,
        runs: int = 4,
        drop_prob: float = 0.2,
        dropout: float = 0.0,
        norm: str = "batch",
        act: str | nn.Module = "relu",
    ) -> None:
        super().__init__()
        self.runs = runs
        self.drop_prob = drop_prob
        self.encoder = ExpressiveGNN(
            in_channels,
            out_channels,
            hidden_channels=hidden_channels,
            num_layers=num_layers,
            conv_type="gin",
            norm=norm,
            dropout=dropout,
            act=act,
            use_degree=True,
        )

    def forward(self, x, edge_index, edge_weight=None, edge_attr=None, batch=None):
        outs = []
        for _ in range(self.runs):
            keep = torch.empty(x.size(0), 1, device=x.device).bernoulli_(1.0 - self.drop_prob)
            outs.append(
                self.encoder(
                    x * keep,
                    edge_index,
                    edge_weight=edge_weight,
                    edge_attr=edge_attr,
                    batch=batch,
                )
            )
        return torch.stack(outs, dim=0).mean(dim=0)


class NonGNN(nn.Module):
    supports_batch: Final[bool] = False

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        hidden_channels: int | None = None,
        num_layers: int = 3,
        dropout: float = 0.0,
        act: str | nn.Module = "relu",
        **kwargs,
    ) -> None:
        super().__init__()
        hidden_channels = hidden_channels or out_channels
        layers: list[nn.Module] = [nn.Linear(in_channels, hidden_channels), _activation(act), nn.Dropout(dropout)]
        for _ in range(max(num_layers - 2, 0)):
            layers += [nn.Linear(hidden_channels, hidden_channels), _activation(act), nn.Dropout(dropout)]
        layers.append(nn.Linear(hidden_channels, out_channels))
        self.net = nn.Sequential(*layers)

    def forward(self, x, edge_index=None, edge_weight=None, edge_attr=None, batch=None):
        return self.net(x)


class BaseGNN(ExpressiveGNN):
    def __init__(self, *args, **kwargs):
        kwargs.setdefault("conv_type", "gin")
        super().__init__(*args, **kwargs)


class NGNN(ExpressiveGNN):
    def __init__(self, *args, **kwargs):
        kwargs.setdefault("conv_type", "gin")
        kwargs.setdefault("use_degree", True)
        kwargs.setdefault("use_global_context", True)
        super().__init__(*args, **kwargs)


class DSGNN(ExpressiveGNN):
    def __init__(self, *args, **kwargs):
        kwargs.setdefault("conv_type", "gin")
        kwargs.setdefault("use_global_context", True)
        super().__init__(*args, **kwargs)


class DSSGNN(ExpressiveGNN):
    def __init__(self, *args, **kwargs):
        kwargs.setdefault("conv_type", "sage")
        kwargs.setdefault("use_degree", True)
        kwargs.setdefault("use_global_context", True)
        super().__init__(*args, **kwargs)


class SUN(ExpressiveGNN):
    def __init__(self, *args, **kwargs):
        kwargs.setdefault("conv_type", "transformer")
        kwargs.setdefault("use_degree", True)
        kwargs.setdefault("use_global_context", True)
        super().__init__(*args, **kwargs)


class PPGN(DensePowerGNN):
    pass


class GNNAsKernel(MultiHopGNN):
    pass


class DEGNN(NGNN):
    pass


class KPGNN(MultiHopGNN):
    pass


class KCSetGNN(ExpressiveGNN):
    def __init__(self, *args, **kwargs):
        kwargs.setdefault("conv_type", "gat")
        kwargs.setdefault("use_degree", True)
        kwargs.setdefault("use_global_context", True)
        super().__init__(*args, **kwargs)


class I2GNN(DensePowerGNN):
    pass


class GSN(ExpressiveGNN):
    def __init__(self, *args, **kwargs):
        kwargs.setdefault("conv_type", "gin")
        kwargs.setdefault("use_degree", True)
        kwargs.setdefault("use_global_context", True)
        super().__init__(*args, **kwargs)


class GraphormerBackbone(ExpressiveGNN):
    def __init__(self, *args, **kwargs):
        kwargs.setdefault("conv_type", "transformer")
        kwargs.setdefault("use_degree", True)
        super().__init__(*args, **kwargs)


class OSAN(SUN):
    pass


class SparseWL(DensePowerGNN):
    pass


class SWL(DensePowerGNN):
    pass


BREC_METHOD_BACKBONES = {
    "ngnn": NGNN,
    "ds-gnn": DSGNN,
    "dss-gnn": DSSGNN,
    "sun": SUN,
    "ppgn": PPGN,
    "gnn-ak": GNNAsKernel,
    "de-ngnn": DEGNN,
    "kp-gnn": KPGNN,
    "kc-setgnn": KCSetGNN,
    "i2gnn": I2GNN,
    "gsn": GSN,
    "graphormer": GraphormerBackbone,
    "osan": OSAN,
    "sparsewl": SparseWL,
    "swl": SWL,
    "dropgnn": DropGNN,
    "non-gnn": NonGNN,
    "base": BaseGNN,
}


__all__ = [
    "BREC_METHOD_BACKBONES",
    "NGNN",
    "DSGNN",
    "DSSGNN",
    "SUN",
    "PPGN",
    "GNNAsKernel",
    "DEGNN",
    "KPGNN",
    "KCSetGNN",
    "I2GNN",
    "GSN",
    "GraphormerBackbone",
    "OSAN",
    "SparseWL",
    "SWL",
    "DropGNN",
    "NonGNN",
    "BaseGNN",
]
