"""Ablation-only CCMamba-S hypergraph variants."""

import torch
import torch.nn as nn
from mamba_ssm import Mamba


class NonSelectiveScan(nn.Module):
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


def to_hyperedge_index(incidence):
    if not isinstance(incidence, torch.Tensor):
        return incidence.coalesce().indices().long()
    if incidence.is_sparse:
        return incidence.coalesce().indices().long()
    if incidence.dim() == 2 and incidence.size(0) == 2:
        return incidence.long()
    return incidence.nonzero(as_tuple=False).t().long()


def scatter_mean(values, index, dim_size):
    out = values.new_zeros((dim_size, values.size(-1)))
    out.index_add_(0, index, values)
    deg = values.new_zeros((dim_size, 1))
    deg.index_add_(0, index, torch.ones((index.numel(), 1), dtype=values.dtype, device=values.device))
    return out / deg.clamp_min(1.0)


class HypergraphMambaAblationLayer(nn.Module):
    def __init__(self, in_channels, out_channels, d_state=16, expand=2, dropout=0.1, ffn_mult=4, variant="full"):
        super().__init__()
        self.variant = variant
        self.use_bimamba = variant != "no_bimamba"
        self.use_backward = variant != "forward_only"
        self.use_selection = variant != "no_selection"
        self.use_inter_rank = variant != "no_inter_rank"
        self.use_residual_ffn = variant != "no_residual_ffn"

        self.linear_in = nn.Linear(in_channels, out_channels)
        self.hyper_out = nn.Linear(out_channels, out_channels)
        self.node_out = nn.Linear(out_channels, out_channels)
        self.inter_rank_replacement = nn.Sequential(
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
        self.dropout = nn.Dropout(dropout)
        self.ffn_norm = nn.LayerNorm(out_channels)
        self.ffn = nn.Sequential(
            nn.Linear(out_channels, out_channels * ffn_mult),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(out_channels * ffn_mult, out_channels),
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

    def forward(self, x, incidence):
        node_idx, hyper_idx = to_hyperedge_index(incidence).to(x.device)
        n_nodes = x.size(0)
        n_edges = int(hyper_idx.max().item()) + 1 if hyper_idx.numel() else 0
        x_in = self.linear_in(x)
        if n_edges == 0:
            hyper = x_in.new_zeros((0, x_in.size(-1)))
            node_msg = torch.zeros_like(x_in)
        elif self.use_inter_rank:
            hyper = scatter_mean(x_in[node_idx], hyper_idx, n_edges)
            if self.use_bimamba:
                hyper = self._scan_branch(self.norm(hyper).unsqueeze(0)).squeeze(0)
            else:
                hyper = self.sum_mlp(hyper)
            hyper = self.hyper_out(hyper)
            node_msg = scatter_mean(hyper[hyper_idx], node_idx, n_nodes)
        else:
            hyper = self.inter_rank_replacement(x_in.new_zeros((n_edges, x_in.size(-1))))
            node_msg = self.inter_rank_replacement(x_in)

        z_h = self.harmonic(x_in)
        z_t = self.node_out(node_msg)
        z_s = self.sum_mlp(x_in + z_t) if not self.use_bimamba else z_t
        gates = torch.softmax(self.gate(torch.cat([z_h, z_s, z_t], dim=-1)), dim=-1)
        z = gates[:, 0:1] * z_h + gates[:, 1:2] * z_s + gates[:, 2:3] * z_t
        z = self.dropout(z)
        if self.use_residual_ffn:
            out = x_in + z
            out = out + self.ffn(self.ffn_norm(out))
        else:
            out = self.residual_replacement(torch.cat([x_in, z], dim=-1))
        return out, hyper


class HypergraphMambaAblation(nn.Module):
    def __init__(
        self,
        in_channels,
        out_channels,
        hidden_dim=128,
        num_heads=1,
        n_layers=2,
        d_state=16,
        expand=2,
        dropout=0.1,
        norm="layer",
        residual=True,
        ffn_mult=4,
        bidirectional=True,
        variant="full",
    ):
        super().__init__()
        self.out_channels = out_channels
        self.n_layers = n_layers
        self.layers = nn.ModuleList()
        for idx in range(n_layers):
            layer_in = in_channels if idx == 0 else hidden_dim
            self.layers.append(
                HypergraphMambaAblationLayer(
                    layer_in,
                    hidden_dim,
                    d_state=d_state,
                    expand=expand,
                    dropout=dropout,
                    ffn_mult=ffn_mult,
                    variant=variant,
                )
            )
        self.out_proj = nn.Linear(hidden_dim, out_channels)

    def forward(self, x, incidence, edge_attr=None, edge_weight=None, num_nodes=None, num_edges=None):
        hyper = None
        for layer in self.layers:
            x, hyper = layer(x, incidence)
        return self.out_proj(x), self.out_proj(hyper) if hyper is not None and hyper.numel() else hyper
