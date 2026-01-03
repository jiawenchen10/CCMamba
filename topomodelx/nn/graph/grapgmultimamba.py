import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_scatter import scatter_add
from mamba_ssm import Mamba
from typing import Final


# ============================================================
# Multi-Head Mamba 基本模块
# ============================================================

class MultiHeadMamba(nn.Module):
    """
    Multi-Head Mamba = 将 hidden 分成 num_heads 份，每份一个 Mamba
    模仿 MultiHeadAttention 的结构
    """
    def __init__(self, d_model, num_heads, d_state=16, expand=2, dropout=0.0):
        super().__init__()
        assert d_model % num_heads == 0, "d_model 必须可以被 num_heads 整除"

        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads

        self.dropout = nn.Dropout(dropout)

        # 建立多个 Mamba，每个头一个
        self.heads = nn.ModuleList([
            Mamba(
                d_model=self.head_dim,
                d_state=d_state,
                expand=expand
            )
            for _ in range(num_heads)
        ])

        # 输出线性层
        self.out_proj = nn.Linear(d_model, d_model)

    def forward(self, x):
        """
        x: [N, d_model]
        """
        N = x.size(0)

        # 分拆头 [N, d_model] → [N, H, D]
        x = x.view(N, self.num_heads, self.head_dim)

        head_outputs = []

        # 每个头单独走 mamba
        for h in range(self.num_heads):
            h_in = x[:, h, :].unsqueeze(1)          # [N, 1, D]
            h_out = self.heads[h](h_in).squeeze(1)  # [N, D]
            head_outputs.append(h_out)

        # concat 所有头
        out = torch.cat(head_outputs, dim=-1)  # [N, d_model]

        return self.out_proj(self.dropout(out))



# ============================================================
# Graph Multi-Head Mamba Layer
# ============================================================

class GMambaLayer(nn.Module):
    """
    Graph Multi-Head Mamba
    """
    def __init__(self, in_channels, out_channels,
                 num_heads=4, d_state=16, expand=2, dropout=0.0):
        super().__init__()

        self.in_proj = nn.Linear(in_channels, out_channels)

        self.mh_mamba = MultiHeadMamba(
            d_model=out_channels,
            num_heads=num_heads,
            d_state=d_state,
            expand=expand,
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

        # 聚合
        agg = scatter_add(msg, row, dim=0, dim_size=x.size(0))

        # 输入投影
        h = self.in_proj(agg)

        # 多头 Mamba
        h = self.mh_mamba(h)

        # 输出投影
        out = self.out_proj(self.dropout(h))
        return out



# ============================================================
# 双向 Multi-Head Mamba Layer
# ============================================================

class BiGMambaLayer(nn.Module):
    """
    Bidirectional Multi-Head GMamba
    """
    def __init__(self, in_channels, out_channels,
                 num_heads=4, d_state=16, expand=2,
                 dropout=0.0, edge_dim=None):
        super().__init__()

        self.edge_proj = nn.Linear(edge_dim, out_channels) if edge_dim else None

        self.input_proj = nn.Linear(in_channels * 2, out_channels)

        self.mh_mamba = MultiHeadMamba(
            d_model=out_channels,
            num_heads=num_heads,
            d_state=d_state,
            expand=expand,
            dropout=dropout
        )

        self.out_proj = nn.Linear(out_channels, out_channels)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, edge_index, edge_weight=None, edge_attr=None):
        row, col = edge_index
        device = x.device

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

        # forward aggregation
        agg_f = scatter_add(msg_f, row, dim=0, dim_size=x.size(0))
        # backward aggregation
        agg_b = scatter_add(msg_b, col, dim=0, dim_size=x.size(0))

        # degree normalization
        deg_f = scatter_add(torch.ones_like(row, dtype=x.dtype), row, dim=0, dim_size=x.size(0))
        deg_b = scatter_add(torch.ones_like(col, dtype=x.dtype), col, dim=0, dim_size=x.size(0))
        agg_f /= deg_f.clamp(min=1).unsqueeze(-1)
        agg_b /= deg_b.clamp(min=1).unsqueeze(-1)

        # concat 双向
        agg = torch.cat([agg_f, agg_b], dim=-1)

        # 投影到 hidden
        h = self.input_proj(agg)

        # Multi-Head Mamba
        h = self.mh_mamba(h)

        # 残差
        out = self.out_proj(self.dropout(h)) + x
        return out



# ============================================================
# 多层 Multi-Head GMamba 网络
# ============================================================

class BiGMambaconv(nn.Module):
    """
    多层双向 Multi-Head GMamba Conv
    """
    def __init__(self, in_channels, out_channels, num_layers=2,
                 num_heads=4, d_state=16, expand=2,
                 dropout=0.0, norm="batch", edge_dim=None):
        super().__init__()

        self.num_layers = num_layers

        layers = []
        for i in range(num_layers):
            in_dim = in_channels if i == 0 else out_channels
            layers.append(
                BiGMambaLayer(
                    in_dim, out_channels,
                    num_heads=num_heads,
                    d_state=d_state,
                    expand=expand,
                    dropout=dropout,
                    edge_dim=edge_dim
                )
            )
        self.layers = nn.ModuleList(layers)

        if norm == "batch":
            self.norms = nn.ModuleList([nn.BatchNorm1d(out_channels) for _ in range(num_layers-1)])
        elif norm == "layer":
            self.norms = nn.ModuleList([nn.LayerNorm(out_channels) for _ in range(num_layers-1)])
        else:
            self.norms = nn.ModuleList([nn.Identity() for _ in range(num_layers-1)])

        self.act = nn.ReLU()

    def forward(self, x, edge_index, edge_weight=None, edge_attr=None):
        for i, layer in enumerate(self.layers):
            x = layer(x, edge_index, edge_weight=edge_weight, edge_attr=edge_attr)

            if i < self.num_layers - 1:
                x = self.norms[i](x)
                x = self.act(x)
        return x



# ============================================================
# GMamba 封装
# ============================================================

class MultiGMamba(nn.Module):
    supports_edge_attr: Final[bool] = True

    def __init__(self, in_channels, out_channels, num_heads=4,
                 num_layers=2, 
                 d_state=16, expand=2,
                 dropout=0.0, norm="batch"):
        super().__init__()

        self.model = BiGMambaconv(
            in_channels, out_channels,
            num_layers=num_layers,
            num_heads=num_heads,
            d_state=d_state,
            expand=expand,
            dropout=dropout,
            norm=norm
        )

    def forward(self, x, edge_index, edge_weight=None, edge_attr=None):
        return self.model(x, edge_index, edge_weight=edge_weight, edge_attr=edge_attr)
