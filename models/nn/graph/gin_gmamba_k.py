import torch
import torch.nn as nn
from torch_geometric.nn import GINConv

from models.nn.graph.graph_mamba_k import GMambaK


class GINGMambaK(nn.Module):
    supports_edge_attr = True

    def __init__(
        self,
        in_channels,
        out_channels,
        gin_layers=2,
        gin_dropout=0.0,
        gin_eps=0.0,
        gin_train_eps=True,
        gin_residual=True,
        num_layers=2,
        d_state=16,
        expand=2,
        dropout=0.0,
        norm="layer",
        act=nn.ReLU(),
        kernel_dim=None,
        structural_hidden=64,
        residual_scale=0.5,
        aggregate_mode="unnormalized",
        feature_map="elu_plus_one",
        use_layernorm=True,
    ):
        super().__init__()
        self.gin_layers = nn.ModuleList(
            [
                GINConv(
                    nn.Sequential(
                        nn.Linear(in_channels if idx == 0 else out_channels, out_channels),
                        nn.ReLU(),
                        nn.Linear(out_channels, out_channels),
                    ),
                    eps=gin_eps,
                    train_eps=gin_train_eps,
                )
                for idx in range(gin_layers)
            ]
        )
        self.gin_norms = nn.ModuleList(
            [nn.LayerNorm(out_channels) for _ in range(gin_layers)]
        )
        self.gin_dropout = nn.Dropout(gin_dropout)
        self.gin_residual = gin_residual
        self.gin_gates = nn.Parameter(torch.zeros(gin_layers))
        self.gin_skip = (
            nn.Identity() if in_channels == out_channels
            else nn.Linear(in_channels, out_channels, bias=False)
        )
        self.act = act if isinstance(act, nn.Module) else nn.ReLU()
        self.mamba_k = GMambaK(
            in_channels=out_channels,
            out_channels=out_channels,
            num_layers=num_layers,
            d_state=d_state,
            expand=expand,
            dropout=dropout,
            norm=norm,
            act=act,
            kernel_dim=kernel_dim,
            structural_hidden=structural_hidden,
            residual_scale=residual_scale,
            aggregate_mode=aggregate_mode,
            feature_map=feature_map,
            use_layernorm=use_layernorm,
        )

    def forward(self, x, edge_index, edge_weight=None, edge_attr=None):
        for idx, (gate, gin, norm) in enumerate(zip(self.gin_gates, self.gin_layers, self.gin_norms)):
            h = gin(x, edge_index)
            h = self.gin_dropout(self.act(norm(h)))
            skip = self.gin_skip(x) if idx == 0 else x
            x = skip + gate * h if self.gin_residual else h
        if not self.gin_layers:
            x = self.gin_skip(x)
        return self.mamba_k(
            x,
            edge_index,
            edge_weight=edge_weight,
            edge_attr=edge_attr,
        )
