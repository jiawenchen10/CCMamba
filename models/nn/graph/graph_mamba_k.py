import torch
import torch.nn as nn
from mamba_ssm import Mamba

from models.nn.kernel_structural import KernelStructuralMix


class GMambaKLayer(nn.Module):
    def __init__(
        self,
        in_channels,
        out_channels,
        d_state=16,
        expand=2,
        dropout=0.0,
        kernel_dim=None,
        structural_hidden=64,
        residual_scale=0.5,
        aggregate_mode="unnormalized",
        feature_map="elu_plus_one",
        use_layernorm=True,
    ):
        super().__init__()
        self.input_proj = nn.Linear(in_channels, out_channels)
        self.kernel_mix = KernelStructuralMix(
            out_channels,
            kernel_dim=kernel_dim,
            structural_hidden=structural_hidden,
            dropout=dropout,
            residual_scale=residual_scale,
            aggregate_mode=aggregate_mode,
            feature_map=feature_map,
            use_layernorm=use_layernorm,
        )
        self.mamba_fwd = Mamba(d_model=out_channels, d_state=d_state, expand=expand)
        self.mamba_bwd = Mamba(d_model=out_channels, d_state=d_state, expand=expand)
        self.fuse = nn.Linear(2 * out_channels, out_channels)
        self.norm = nn.LayerNorm(out_channels) if use_layernorm else nn.Identity()
        self.ffn = nn.Sequential(
            nn.Linear(out_channels, 2 * out_channels),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(2 * out_channels, out_channels),
            nn.Dropout(dropout),
        )
        self.dropout = nn.Dropout(dropout)
        self.residual_scale = residual_scale

    def forward(self, x, edge_index, edge_weight=None, edge_attr=None):
        x = self.input_proj(x)
        weight = edge_weight if edge_weight is not None else edge_attr
        x = x + self.residual_scale * self.dropout(
            self.kernel_mix(x, edge_index, weight)
        )

        seq = self.norm(x).unsqueeze(0)
        y_fwd = self.mamba_fwd(seq)
        y_bwd = torch.flip(self.mamba_bwd(torch.flip(seq, dims=[1])), dims=[1])
        y = self.fuse(torch.cat([y_fwd, y_bwd], dim=-1)).squeeze(0)
        x = x + self.dropout(y)
        return x + self.ffn(self.norm(x))


class GMambaK(nn.Module):
    supports_edge_attr = True

    def __init__(
        self,
        in_channels,
        out_channels,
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
        self.layers = nn.ModuleList()
        for layer_idx in range(num_layers):
            self.layers.append(
                GMambaKLayer(
                    in_channels if layer_idx == 0 else out_channels,
                    out_channels,
                    d_state=d_state,
                    expand=expand,
                    dropout=dropout,
                    kernel_dim=kernel_dim,
                    structural_hidden=structural_hidden,
                    residual_scale=residual_scale,
                    aggregate_mode=aggregate_mode,
                    feature_map=feature_map,
                    use_layernorm=use_layernorm,
                )
            )
        self.act = act if isinstance(act, nn.Module) else nn.ReLU()
        if norm == "batch":
            self.norms = nn.ModuleList(
                [nn.BatchNorm1d(out_channels) for _ in range(max(num_layers - 1, 0))]
            )
        elif norm == "layer" and use_layernorm:
            self.norms = nn.ModuleList(
                [nn.LayerNorm(out_channels) for _ in range(max(num_layers - 1, 0))]
            )
        else:
            self.norms = nn.ModuleList(
                [nn.Identity() for _ in range(max(num_layers - 1, 0))]
            )

    def forward(self, x, edge_index, edge_weight=None, edge_attr=None):
        for layer_idx, layer in enumerate(self.layers):
            x = layer(x, edge_index, edge_weight=edge_weight, edge_attr=edge_attr)
            if layer_idx < len(self.layers) - 1:
                x = self.act(self.norms[layer_idx](x))
        return x
