"""Ablation-only CCMamba-S graph variants."""

import torch
import torch.nn as nn
from mamba_ssm import Mamba


class NonSelectiveScan(nn.Module):
    """Input-independent sequence mixer used for the w/o selection variant."""

    def __init__(self, channels, kernel_size=7, dropout=0.1):
        super().__init__()
        self.conv = nn.Conv1d(
            channels,
            channels,
            kernel_size=kernel_size,
            padding=kernel_size // 2,
            groups=channels,
        )
        self.proj = nn.Linear(channels, channels)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.dropout(self.proj(self.conv(x.transpose(1, 2)).transpose(1, 2)))


def edge_mean(x, edge_index, edge_weight=None):
    row, col = edge_index.long()
    msg = x[col]
    if edge_weight is not None:
        msg = msg * edge_weight.view(-1, 1).to(x.device)
    out = x.new_zeros(x.shape)
    out.index_add_(0, row, msg)
    deg = x.new_zeros((x.size(0), 1))
    weight = (
        edge_weight.view(-1, 1).to(x.device)
        if edge_weight is not None
        else torch.ones((row.numel(), 1), dtype=x.dtype, device=x.device)
    )
    deg.index_add_(0, row, weight)
    return out / deg.clamp_min(1.0)


class GraphMambaAblationLayer(nn.Module):
    def __init__(self, in_channels, out_channels, d_state=16, expand=2, dropout=0.0, variant="full"):
        super().__init__()
        self.variant = variant
        self.use_bimamba = variant != "no_bimamba"
        self.use_backward = variant != "forward_only"
        self.use_selection = variant != "no_selection"
        self.use_topology = variant != "no_inter_rank"
        self.use_residual_ffn = variant != "no_residual_ffn"

        self.input_proj = nn.Linear(in_channels, out_channels)
        self.topo_proj = nn.Linear(out_channels, out_channels)
        self.topology_replacement = nn.Sequential(
            nn.LayerNorm(out_channels),
            nn.Linear(out_channels, out_channels * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(out_channels * 2, out_channels),
        )
        self.harmonic = nn.Sequential(
            nn.LayerNorm(out_channels),
            nn.Linear(out_channels, out_channels * 2),
            nn.GELU(),
            nn.Linear(out_channels * 2, out_channels),
        )

        if self.use_bimamba:
            if self.use_selection:
                self.scan_fwd = Mamba(d_model=out_channels, d_state=d_state, expand=expand)
                self.scan_bwd = Mamba(d_model=out_channels, d_state=d_state, expand=expand)
            else:
                self.scan_fwd = NonSelectiveScan(out_channels, dropout=dropout)
                self.scan_bwd = NonSelectiveScan(out_channels, dropout=dropout)
            self.scan_fuse = nn.Linear(out_channels * (2 if self.use_backward else 1), out_channels)
        else:
            self.sum_mlp = nn.Sequential(
                nn.LayerNorm(out_channels),
                nn.Linear(out_channels, out_channels * 2),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(out_channels * 2, out_channels),
            )

        self.gate = nn.Linear(out_channels * 3, 3)
        self.norm = nn.LayerNorm(out_channels)
        self.out_proj = nn.Linear(out_channels, out_channels)
        self.dropout = nn.Dropout(dropout)
        self.ffn_norm = nn.LayerNorm(out_channels)
        self.ffn = nn.Sequential(
            nn.Linear(out_channels, out_channels * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(out_channels * 2, out_channels),
            nn.Dropout(dropout),
        )
        self.residual_replacement = nn.Sequential(
            nn.LayerNorm(out_channels * 2),
            nn.Linear(out_channels * 2, out_channels),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(out_channels, out_channels),
        )

    def _scan_branch(self, seq):
        y_fwd = self.scan_fwd(seq)
        if not self.use_backward:
            return self.scan_fuse(y_fwd)
        y_bwd = torch.flip(self.scan_bwd(torch.flip(seq, dims=[1])), dims=[1])
        return self.scan_fuse(torch.cat([y_fwd, y_bwd], dim=-1))

    def forward(self, x, edge_index, edge_weight=None):
        h = self.input_proj(x)
        topo = edge_mean(h, edge_index, edge_weight) if self.use_topology else self.topology_replacement(h)
        z_t = self.topo_proj(topo)
        z_h = self.harmonic(h)
        if self.use_bimamba:
            z_s = self._scan_branch(self.norm(topo if self.use_topology else h).unsqueeze(0)).squeeze(0)
        else:
            z_s = self.sum_mlp(h + z_t)

        gates = torch.softmax(self.gate(torch.cat([z_h, z_s, z_t], dim=-1)), dim=-1)
        z = gates[:, 0:1] * z_h + gates[:, 1:2] * z_s + gates[:, 2:3] * z_t
        z = self.dropout(self.out_proj(z))
        if self.use_residual_ffn:
            out = h + z
            out = out + self.ffn(self.ffn_norm(out))
            return out
        return self.residual_replacement(torch.cat([h, z], dim=-1))


class GMambaAblation(nn.Module):
    supports_edge_attr = False
    supports_norm_batch = False

    def __init__(
        self,
        in_channels,
        out_channels,
        num_layers=2,
        d_state=16,
        expand=2,
        dropout=0.0,
        norm="batch",
        act=nn.ReLU(),
        variant="full",
    ):
        super().__init__()
        self.out_channels = out_channels
        self.num_layers = num_layers
        self.act = act if isinstance(act, nn.Module) else nn.ReLU()
        self.layers = nn.ModuleList()
        for idx in range(num_layers):
            layer_in = in_channels if idx == 0 else out_channels
            self.layers.append(
                GraphMambaAblationLayer(
                    layer_in,
                    out_channels,
                    d_state=d_state,
                    expand=expand,
                    dropout=dropout,
                    variant=variant,
                )
            )
        if norm == "batch":
            self.norms = nn.ModuleList([nn.BatchNorm1d(out_channels) for _ in range(num_layers - 1)])
        elif norm == "layer":
            self.norms = nn.ModuleList([nn.LayerNorm(out_channels) for _ in range(num_layers - 1)])
        else:
            self.norms = nn.ModuleList([nn.Identity() for _ in range(num_layers - 1)])

    def forward(self, x, edge_index, edge_weight=None, edge_attr=None):
        for idx, layer in enumerate(self.layers):
            x = layer(x, edge_index, edge_weight=edge_weight)
            if idx < self.num_layers - 1:
                x = self.act(self.norms[idx](x))
        return x
