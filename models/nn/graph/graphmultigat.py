import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_scatter import scatter_add
from typing import Final


class MultiHeadAttention(nn.Module):
    """
    Multi-Head Self-Attention
    输入:  [N, d_model]
    输出:  [N, d_model]
    """
    def __init__(self, d_model, num_heads, dropout=0.0):
        super().__init__()
        assert d_model % num_heads == 0

        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.scale = self.head_dim ** -0.5

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)

        self.out_proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        """
        x: [N, d_model]
        """
        N = x.size(0)

        Q = self.q_proj(x)
        K = self.k_proj(x)
        V = self.v_proj(x)

        # [N, H, D]
        Q = Q.view(N, self.num_heads, self.head_dim)
        K = K.view(N, self.num_heads, self.head_dim)
        V = V.view(N, self.num_heads, self.head_dim)

        # Attention score: [H, N, N]
        attn = torch.einsum("nhd,mhd->hnm", Q, K) * self.scale
        attn = F.softmax(attn, dim=-1)
        attn = self.dropout(attn)

        # 输出: [N, H, D] → [N, d_model]
        out = torch.einsum("hnm,mhd->nhd", attn, V)
        out = out.reshape(N, self.d_model)

        return self.out_proj(out)


class GAttentionLayer(nn.Module):
    """
    Graph Multi-Head Attention
    （结构与 GMambaLayer 完全一致）
    """
    def __init__(
        self,
        in_channels,
        out_channels,
        num_heads=4,
        dropout=0.0,
    ):
        super().__init__()

        self.in_proj = nn.Linear(in_channels, out_channels)

        self.mh_attn = MultiHeadAttention(
            d_model=out_channels,
            num_heads=num_heads,
            dropout=dropout
        )

        self.out_proj = nn.Linear(out_channels, out_channels)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, edge_index, edge_weight=None, edge_attr=None):
        row, col = edge_index

        msg = x[col]

        if edge_weight is not None:
            msg = msg * edge_weight.view(-1, 1)

        if edge_attr is not None:
            msg = msg + edge_attr

        # 邻居聚合
        agg = scatter_add(msg, row, dim=0, dim_size=x.size(0))

        h = self.in_proj(agg)

        # Multi-Head Attention
        h = self.mh_attn(h)

        out = self.out_proj(self.dropout(h))
        return out

class BiGAttentionLayer(nn.Module):
    """
    Bidirectional Graph Multi-Head Attention
    （对齐 BiGMambaLayer）
    """
    def __init__(
        self,
        in_channels,
        out_channels,
        num_heads=4,
        dropout=0.0,
        edge_dim=None,
    ):
        super().__init__()

        self.edge_proj = nn.Linear(edge_dim, out_channels) if edge_dim else None
        self.input_proj = nn.Linear(in_channels * 2, out_channels)

        self.mh_attn = MultiHeadAttention(
            d_model=out_channels,
            num_heads=num_heads,
            dropout=dropout
        )

        self.out_proj = nn.Linear(out_channels, out_channels)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, edge_index, edge_weight=None, edge_attr=None):
        row, col = edge_index

        msg_f = x[col]
        msg_b = x[row]

        if edge_weight is not None:
            ew = edge_weight.view(-1, 1)
            msg_f = msg_f * ew
            msg_b = msg_b * ew

        if edge_attr is not None and self.edge_proj is not None:
            e = self.edge_proj(edge_attr)
            msg_f = msg_f + e
            msg_b = msg_b + e

        # forward / backward aggregation
        agg_f = scatter_add(msg_f, row, dim=0, dim_size=x.size(0))
        agg_b = scatter_add(msg_b, col, dim=0, dim_size=x.size(0))

        # degree normalization
        deg_f = scatter_add(torch.ones_like(row, dtype=x.dtype), row, dim=0, dim_size=x.size(0))
        deg_b = scatter_add(torch.ones_like(col, dtype=x.dtype), col, dim=0, dim_size=x.size(0))
        agg_f /= deg_f.clamp(min=1).unsqueeze(-1)
        agg_b /= deg_b.clamp(min=1).unsqueeze(-1)

        agg = torch.cat([agg_f, agg_b], dim=-1)

        h = self.input_proj(agg)

        # Multi-Head Attention
        h = self.mh_attn(h)

        # 残差
        out = self.out_proj(self.dropout(h)) + x
        return out

class BiGAttentionConv(nn.Module):
    """
    多层双向 Graph Multi-Head Attention
    """
    def __init__(
        self,
        in_channels,
        out_channels,
        num_layers=2,
        num_heads=4,
        dropout=0.0,
        norm="batch",
        edge_dim=None,
    ):
        super().__init__()

        self.num_layers = num_layers

        layers = []
        for i in range(num_layers):
            in_dim = in_channels if i == 0 else out_channels
            layers.append(
                BiGAttentionLayer(
                    in_dim,
                    out_channels,
                    num_heads=num_heads,
                    dropout=dropout,
                    edge_dim=edge_dim,
                )
            )
        self.layers = nn.ModuleList(layers)

        if norm == "batch":
            self.norms = nn.ModuleList(
                [nn.BatchNorm1d(out_channels) for _ in range(num_layers - 1)]
            )
        elif norm == "layer":
            self.norms = nn.ModuleList(
                [nn.LayerNorm(out_channels) for _ in range(num_layers - 1)]
            )
        else:
            self.norms = nn.ModuleList(
                [nn.Identity() for _ in range(num_layers - 1)]
            )

        self.act = nn.ReLU()

    def forward(self, x, edge_index, edge_weight=None, edge_attr=None):
        for i, layer in enumerate(self.layers):
            x = layer(x, edge_index, edge_weight=edge_weight, edge_attr=edge_attr)
            if i < self.num_layers - 1:
                x = self.norms[i](x)
                x = self.act(x)
        return x



class MultiGAT(nn.Module):
    """
    Graph Attention Network（Mamba-free）
    """
    supports_edge_attr: Final[bool] = True

    def __init__(
        self,
        in_channels,
        out_channels,
        num_layers=2,
        num_heads=4,
        dropout=0.0,
        norm="batch",
    ):
        super().__init__()

        self.model = BiGAttentionConv(
            in_channels,
            out_channels,
            num_layers=num_layers,
            num_heads=num_heads,
            dropout=dropout,
            norm=norm,
        )

    def forward(self, x, edge_index, edge_weight=None, edge_attr=None):
        return self.model(x, edge_index, edge_weight=edge_weight, edge_attr=edge_attr)
