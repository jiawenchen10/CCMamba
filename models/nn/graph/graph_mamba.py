import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_scatter import scatter_add
from mamba_ssm import Mamba
from typing import Final
from torch_geometric.nn.conv import MessagePassing

__all__ = ["GMamba"]



class GMambaLayer(nn.Module):
    """
    单层 GMamba 用于消息传递
    """
    def __init__(self, in_channels, out_channels, d_state=16, expand=2, dropout=0.0):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.dropout = nn.Dropout(dropout)

        # 输入投影
        self.input_proj = nn.Linear(in_channels, out_channels)

        # Mamba 块
        self.mamba = Mamba(d_model=out_channels, d_state=d_state, expand=expand)

        # 输出投影
        self.out_proj = nn.Linear(out_channels, out_channels)

    def forward(self, x, edge_index, edge_weight=None,  edge_attr=None):
        row, col = edge_index  # row=target, col=source
        messages = x[col]


        if edge_weight is not None:
            messages = messages * edge_weight.view(-1, 1)

        if edge_attr is not None:
            messages = messages + edge_attr  # 简单的边特征融合

        # 邻居聚合
        agg = scatter_add(messages, row, dim=0, dim_size=x.size(0))  # [num_nodes, hidden]


        agg = self.input_proj(agg)         # 先做输入投影

        # Mamba 输入: [B, L, D]，这里 B=num_nodes, L=1
        mamba_in = agg.unsqueeze(1)  # [num_nodes, 1, hidden]
        mamba_out = self.mamba(mamba_in).squeeze(1)  # [num_nodes, hidden]

        out = self.out_proj(self.dropout(mamba_out))
        return out


class GMambaconv(nn.Module):
    """
    多层 GMamba 网络，支持 norm 和 dropout
    """
    def __init__(self, in_channels, out_channels, num_layers=2,
                 d_state=16, expand=2, dropout=0.0, norm="batch", act=nn.ReLU()):
        super().__init__()
        self.num_layers = num_layers
        self.act = nn.ReLU()
        self.hidden_channels = out_channels

        layers = []
        norms = []
        # 输入层
        layers.append(GMambaLayer(in_channels, self.hidden_channels,
                                  d_state=d_state, expand=expand, dropout=dropout))

        # 中间层
        for _ in range(self.num_layers - 2):
            layers.append(GMambaLayer(self.hidden_channels, self.hidden_channels,
                                      d_state=d_state, expand=expand, dropout=dropout))
        # 输出层
        if self.num_layers > 1:
            layers.append(GMambaLayer(self.hidden_channels, out_channels,
                                      d_state=d_state, expand=expand, dropout=dropout))

        self.layers = nn.ModuleList(layers)

        # norm 选择
        if norm == "batch":
            norms = [nn.BatchNorm1d(self.hidden_channels) for _ in range(self.num_layers - 1)]
        elif norm == "layer":
            norms = [nn.LayerNorm(self.hidden_channels) for _ in range(self.num_layers - 1)]
        else:
            norms = [nn.Identity() for _ in range(self.num_layers - 1)]

        self.norms = nn.ModuleList(norms)

    def forward(self, x, edge_index, edge_attr=None, edge_weight=None):
        device = x.device
        edge_index = edge_index.to(device)
        if edge_attr is not None:
            edge_attr = edge_attr.to(device)

        for i, layer in enumerate(self.layers):
            if edge_attr is not None:
                x = layer(x, edge_index, edge_attr)
            else:
                x = layer(x, edge_index)

            if i < self.num_layers - 1:  # 不是最后一层
                x = self.norms[i](x)
                x = self.act(x)
        return x


class BiGMambaLayer(nn.Module):
    """
    双向 GMamba 层，支持边特征融合、残差连接和度归一化
    """
    def __init__(self, in_channels, out_channels, d_state=16, expand=2, dropout=0.0, edge_dim=None):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.dropout = nn.Dropout(dropout)

        # 输入投影
        self.input_proj = nn.Linear(in_channels * 2, out_channels)

        # 边特征投影
        if edge_dim is not None:
            self.edge_proj = nn.Linear(edge_dim, out_channels)
        else:
            self.edge_proj = None

        # Mamba 块
        self.mamba = Mamba(d_model=out_channels, d_state=d_state, expand=expand)

        # 输出投影
        self.out_proj = nn.Linear(out_channels, out_channels)

    def forward(self, x, edge_index, edge_attr=None, edge_weight=None):
        row, col = edge_index  # row=target, col=source
        device = x.device

        # forward: source -> target
        msg_f = x[col]
        # backward: target -> source
        msg_b = x[row]

        # 边权重处理
        if edge_weight is not None:
            edge_weight = edge_weight.view(-1, 1)
            msg_f = msg_f * edge_weight
            msg_b = msg_b * edge_weight

        # 边特征融合
        if edge_attr is not None and self.edge_proj is not None:
            e_feat = self.edge_proj(edge_attr)
            msg_f = msg_f + e_feat
            msg_b = msg_b + e_feat

        # 邻居聚合
        agg_f = scatter_add(msg_f, row, dim=0, dim_size=x.size(0))
        agg_b = scatter_add(msg_b, col, dim=0, dim_size=x.size(0))

        # 度归一化
        deg_f = scatter_add(torch.ones_like(row, dtype=x.dtype, device=device), row, dim=0, dim_size=x.size(0))
        deg_b = scatter_add(torch.ones_like(col, dtype=x.dtype, device=device), col, dim=0, dim_size=x.size(0))
        agg_f = agg_f / deg_f.clamp(min=1).view(-1, 1)
        agg_b = agg_b / deg_b.clamp(min=1).view(-1, 1)

        # 拼接双向特征
        agg = torch.cat([agg_f, agg_b], dim=-1)

        # 输入投影
        agg = self.input_proj(agg)

        # Mamba 输入
        mamba_in = agg.unsqueeze(1)  # [num_nodes, 1, hidden]
        mamba_out = self.mamba(mamba_in).squeeze(1)

        # 输出投影 + 残差
        out = self.out_proj(self.dropout(mamba_out)) + x  # 残差连接
        return out


class BiGMambaconv(nn.Module):
    """
    多层 BiGMamba 网络，支持 norm 和 dropout
    """
    def __init__(self, in_channels, out_channels, num_layers=2,
                 d_state=16, expand=2, dropout=0.0, norm="batch", edge_dim=None, act=nn.ReLU()):
        super().__init__()
        self.num_layers = num_layers
        self.act = nn.ReLU()
        self.hidden_channels = out_channels

        layers = []
        for i in range(num_layers):
            in_dim = in_channels if i == 0 else out_channels
            layers.append(BiGMambaLayer(in_dim, out_channels, d_state=d_state, expand=expand, dropout=dropout, edge_dim=edge_dim))
        self.layers = nn.ModuleList(layers)

        # norm 选择
        if norm == "batch":
            self.norms = nn.ModuleList([nn.BatchNorm1d(out_channels) for _ in range(num_layers - 1)])
        elif norm == "layer":
            self.norms = nn.ModuleList([nn.LayerNorm(out_channels) for _ in range(num_layers - 1)])
        else:
            self.norms = nn.ModuleList([nn.Identity() for _ in range(num_layers - 1)])

    def forward(self, x, edge_index, edge_attr=None, edge_weight=None):
        for i, layer in enumerate(self.layers):
            x = layer(x, edge_index, edge_attr=edge_attr, edge_weight=edge_weight)
            if i < self.num_layers - 1:  # 非最后一层
                x = self.norms[i](x)
                x = self.act(x)
        return x




class GMamba(nn.Module):
    """
    Graph GMamba 网络包装
    """
    supports_edge_attr: Final[bool] = True
    supports_edge_attr: Final[bool] = True
    supports_norm_batch: Final[bool]

    def __init__(self, in_channels, out_channels,
                 num_layers=2, d_state=16, expand=2,
                 dropout=0.0, norm="batch", act=nn.ReLU()):
        
        super().__init__()

        self.model = BiGMambaconv(in_channels, out_channels,
                                num_layers=num_layers, d_state=d_state,
                                expand=expand, dropout=dropout,
                                norm=norm, act=act)


    def forward(self, x, edge_index, edge_weight=None, edge_attr=None):
        return self.model(x, edge_index, edge_weight=edge_weight, edge_attr=edge_attr)







# ===== 测试代码 =====
# if __name__ == "__main__":
#     num_nodes = 40
#     in_dim = 16
#     out_dim = 32

#     x = torch.randn(num_nodes, in_dim).cuda()
#     edge_index = torch.randint(0, num_nodes, (2, 100)).cuda()

# in_dim = 16
# out_dim = 32
# model = GMamba(in_channels=in_dim, out_channels=out_dim,
#                 num_layers=3).cuda()
# print(model)
# out = model(x, edge_index)
# print("输出形状:", out.shape)  # 期望: [num_nodes, out_dim]
