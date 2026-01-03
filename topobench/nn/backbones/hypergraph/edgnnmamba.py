import torch
import torch.nn as nn
import torch.nn.functional as F
import torch_scatter
from mamba_ssm import Mamba
from typing import Final

__all__ = ["EDGNN_GMambaHybrid"]

# ===== MLP =====
class MLP(nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels,
                 num_layers, dropout=0.5, Normalization="bn", InputNorm=False):
        super().__init__()
        self.lins = nn.ModuleList()
        self.norms = nn.ModuleList()
        self.InputNorm = InputNorm

        # Layer setup
        norm_cls = {"bn": nn.BatchNorm1d, "ln": nn.LayerNorm, "None": nn.Identity}[Normalization]
        if num_layers == 1:
            self.norms.append(norm_cls(in_channels) if InputNorm else nn.Identity())
            self.lins.append(nn.Linear(in_channels, out_channels))
        else:
            self.norms.append(norm_cls(in_channels) if InputNorm else nn.Identity())
            self.lins.append(nn.Linear(in_channels, hidden_channels))
            self.norms.append(norm_cls(hidden_channels))
            for _ in range(num_layers - 2):
                self.lins.append(nn.Linear(hidden_channels, hidden_channels))
                self.norms.append(norm_cls(hidden_channels))
            self.lins.append(nn.Linear(hidden_channels, out_channels))

        self.dropout = dropout

    def reset_parameters(self):
        for lin in self.lins:
            lin.reset_parameters()
        for norm in self.norms:
            if not isinstance(norm, nn.Identity):
                norm.reset_parameters()

    def forward(self, x):
        x = self.norms[0](x)
        for i, lin in enumerate(self.lins[:-1]):
            x = lin(x)
            x = F.relu(x, inplace=True)
            x = self.norms[i + 1](x)
            x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.lins[-1](x)
        return x

# ===== Equivariant Set Convolution =====
class EquivSetConv(nn.Module):
    def __init__(self, in_features, out_features, mlp1_layers=1, mlp2_layers=1,
                 alpha=0.5, aggr='add', dropout=0.0, normalization='bn', input_norm=False):
        super().__init__()
        self.alpha = alpha
        self.aggr = aggr

        self.W1 = MLP(in_features, out_features, out_features, mlp1_layers,
                      dropout, normalization, input_norm)
        self.W2 = MLP(out_features, out_features, out_features, mlp2_layers,
                      dropout, normalization, input_norm)

    def reset_parameters(self):
        self.W1.reset_parameters()
        self.W2.reset_parameters()

    def forward(self, X, src, dst, X0):
        N = X.shape[0]
        # Node -> Edge aggregation
        Xve = X[src]
        Xe = torch_scatter.scatter(Xve, dst, dim=0, reduce=self.aggr, dim_size=N)
        Xe = self.W1(Xe)
        # Edge -> Node aggregation
        Xev = Xe[dst]
        Xv = torch_scatter.scatter(Xev, src, dim=0, reduce=self.aggr, dim_size=N)
        # Residual combination
        Xi = (1 - self.alpha) * Xv + self.alpha * X0
        return self.W2(Xi)

# ===== Mamba Node Updater =====
class GMambaNodeUpdater(nn.Module):
    def __init__(self, in_channels, out_channels, d_state=16, expand=2, dropout=0.0):
        super().__init__()
        assert in_channels == out_channels, "GMambaNodeUpdater assumes residual connection"
        self.dropout = nn.Dropout(dropout)
        self.input_proj = nn.Linear(in_channels, out_channels)
        self.mamba = Mamba(d_model=out_channels, d_state=d_state, expand=expand)
        self.out_proj = nn.Linear(out_channels, out_channels)

    def forward(self, x):
        x_proj = self.input_proj(x).unsqueeze(1)  # [N, 1, D]
        m_out = self.mamba(x_proj).squeeze(1)     # [N, D]
        return x + self.dropout(self.out_proj(m_out))

# ===== EDGNN_GMambaHybrid =====
class HpergraphMamba(nn.Module):
    supports_edge_attr: Final[bool] = True
    supports_norm_batch: Final[bool] = True

    def __init__(self, in_channels, out_channels, num_layers=2,
                 d_state=16, expand=2, dropout=0.1,
                 norm="layer", activation="relu", edconv_type="EquivSet",
                 restart_alpha=0.5, use_mamba_update=True, mamba_every_n=1,
                 mlp1_layers=1, mlp2_layers=1, **kwargs):
        super().__init__()
        self.num_layers = num_layers
        self.use_mamba_update = use_mamba_update
        self.mamba_every_n = mamba_every_n
        self.hidden_channels = out_channels

        # Activation
        act_map = {"relu": nn.ReLU(), "prelu": nn.PReLU(),
                   "Id": nn.Identity(), "silu": nn.SiLU()}
        self.act = act_map[activation]

        # Input projection
        if in_channels != out_channels:
            self.input_proj = nn.Linear(in_channels, out_channels)
        else:
            self.input_proj = nn.Identity()
        self.input_drop = nn.Dropout(dropout)
        self.dropout = nn.Dropout(dropout)

        # EquivSetConv Layers
        if edconv_type != "EquivSet":
            raise NotImplementedError(f"{edconv_type} not supported")
        self.conv = EquivSetConv(in_channels=out_channels, out_features=out_channels,
                                 mlp1_layers=mlp1_layers, mlp2_layers=mlp2_layers,
                                 alpha=restart_alpha, dropout=dropout, **kwargs)
        self.convs = nn.ModuleList([
            EquivSetConv(in_features=out_channels, out_features=out_channels,
                         mlp1_layers=mlp1_layers, mlp2_layers=mlp2_layers,
                         alpha=restart_alpha, dropout=dropout, **kwargs)
            for _ in range(num_layers - 1)
        ])

        # Mamba Updaters
        if use_mamba_update:
            self.mamba_updaters = nn.ModuleList([
                GMambaNodeUpdater(out_channels, out_channels,
                                  d_state=d_state, expand=expand, dropout=dropout)
                for _ in range(num_layers)
            ])

        # Norm Layers
        if norm == "batch":
            self.norms = nn.ModuleList([nn.BatchNorm1d(out_channels) for _ in range(num_layers)])
        elif norm == "layer":
            self.norms = nn.ModuleList([nn.LayerNorm(out_channels) for _ in range(num_layers)])
        else:
            self.norms = nn.ModuleList([nn.Identity() for _ in range(num_layers)])

        # Output projection
        self.output_proj = nn.Linear(out_channels, out_channels)
        self.reset_parameters()

    def reset_parameters(self):
        self.conv.reset_parameters()
        for conv in self.convs:
            conv.reset_parameters()
        if self.use_mamba_update:
            for m in self.mamba_updaters:
                m.reset_parameters()
        self.output_proj.reset_parameters()

    def forward(self, x, edge_index, edge_attr=None, edge_weight=None, batch=None):
        device = x.device
        edge_index = edge_index.to(device)

        # Input projection
        x = self.input_proj(x)
        x0 = x

        for i in range(self.num_layers):
            x = self.input_drop(x)
            # EquivSetConv
            if i == 0:
                x = self.conv(x, edge_index[0], edge_index[1], x0)
            else:
                x = self.convs[i - 1](x, edge_index[0], edge_index[1], x0)
            # Norm & Activation
            x = self.norms[i](x)
            x = self.act(x)
            x = self.dropout(x)
            # Mamba update
            if self.use_mamba_update and (i + 1) % self.mamba_every_n == 0:
                x = self.mamba_updaters[i](x)
        return self.output_proj(x)


# ===== 测试 =====
# if __name__ == "__main__":
#     model = EDGNN_GMambaHybrid(
#         in_channels=32,
#         out_channels=64,
#         num_layers=3,
#         d_state=32,
#         expand=2,
#         dropout=0.1,
#         norm="layer",
#         activation="silu",
#         edconv_type="EquivSet",
#         use_mamba_update=True,
#         mamba_every_n=1,
#         mlp1_layers=2,
#         mlp2_layers=2
#     ).cuda()

#     x = torch.randn(100, 32).cuda()
#     edge_index = torch.randint(0, 100, (2, 200)).cuda()
#     out = model(x, edge_index)
#     print(f"Output shape: {out.shape}")  # [100, 64]
