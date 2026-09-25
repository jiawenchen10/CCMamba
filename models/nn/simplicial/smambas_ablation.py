"""Ablation-only CCMamba-S simplicial variants."""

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


def sparse_mm_or_zero(matrix, x, rows=None):
    if matrix is None:
        return x.new_zeros((rows or x.size(0), x.size(-1)))
    if matrix.is_sparse:
        return torch.sparse.mm(matrix.coalesce(), x)
    return matrix @ x


class SimplicialAblationLayer(nn.Module):
    def __init__(self, channels, sc_order=2, d_state=16, expand=2, dropout=0.1, ffn_mult=4, variant="full"):
        super().__init__()
        self.max_rank = sc_order
        self.variant = variant
        self.use_bimamba = variant != "no_bimamba"
        self.use_backward = variant != "forward_only"
        self.use_selection = variant != "no_selection"
        self.use_inter_rank = variant != "no_inter_rank"
        self.use_residual_ffn = variant != "no_residual_ffn"

        self.pre = nn.ModuleList()
        self.harmonic = nn.ModuleList()
        self.topo_proj = nn.ModuleList()
        self.norm = nn.ModuleList()
        self.gate = nn.ModuleList()
        self.out_proj = nn.ModuleList()
        self.ffn_norm = nn.ModuleList()
        self.ffn = nn.ModuleList()
        self.scan_fwd = nn.ModuleList()
        self.scan_bwd = nn.ModuleList()
        self.scan_fuse = nn.ModuleList()
        self.sum_mlp = nn.ModuleList()
        self.cross_replace = nn.ModuleList()
        self.topo_replace = nn.ModuleList()
        self.residual_replacement = nn.ModuleList()

        for rank in range(sc_order + 1):
            inputs = channels * (2 if rank in (0, sc_order) else 3)
            self.pre.append(nn.Linear(inputs, channels))
            replace_width = channels if rank in (0, sc_order) else channels * 2
            self.cross_replace.append(
                nn.Sequential(
                    nn.LayerNorm(channels),
                    nn.Linear(channels, replace_width),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(replace_width, replace_width),
                )
            )
            self.topo_replace.append(
                nn.Sequential(
                    nn.LayerNorm(channels),
                    nn.Linear(channels, channels * 2),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(channels * 2, channels),
                )
            )
            self.harmonic.append(
                nn.Sequential(nn.LayerNorm(channels), nn.Linear(channels, channels * 2), nn.GELU(), nn.Linear(channels * 2, channels))
            )
            self.topo_proj.append(nn.Linear(channels, channels))
            self.norm.append(nn.LayerNorm(channels))
            self.gate.append(nn.Linear(channels * 3, 3))
            self.out_proj.append(nn.Linear(channels, channels))
            self.ffn_norm.append(nn.LayerNorm(channels))
            self.ffn.append(
                nn.Sequential(
                    nn.Linear(channels, channels * ffn_mult),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(channels * ffn_mult, channels),
                    nn.Dropout(dropout),
                )
            )
            self.residual_replacement.append(
                nn.Sequential(
                    nn.LayerNorm(channels * 2),
                    nn.Linear(channels * 2, channels),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(channels, channels),
                )
            )
            if self.use_bimamba:
                if self.use_selection:
                    self.scan_fwd.append(Mamba(d_model=channels, d_state=d_state, expand=expand))
                    self.scan_bwd.append(Mamba(d_model=channels, d_state=d_state, expand=expand))
                else:
                    self.scan_fwd.append(NonSelectiveScan(channels, dropout=dropout))
                    self.scan_bwd.append(NonSelectiveScan(channels, dropout=dropout))
                self.scan_fuse.append(nn.Linear(channels * (2 if self.use_backward else 1), channels))
                self.sum_mlp.append(nn.Identity())
            else:
                self.scan_fwd.append(nn.Identity())
                self.scan_bwd.append(nn.Identity())
                self.scan_fuse.append(nn.Identity())
                self.sum_mlp.append(
                    nn.Sequential(nn.LayerNorm(channels), nn.Linear(channels, channels * 2), nn.GELU(), nn.Dropout(dropout), nn.Linear(channels * 2, channels))
                )
        self.dropout = nn.Dropout(dropout)

    def _scan(self, x, rank):
        seq = self.norm[rank](x).unsqueeze(0)
        y_fwd = self.scan_fwd[rank](seq)
        if not self.use_backward:
            return self.scan_fuse[rank](y_fwd).squeeze(0)
        y_bwd = torch.flip(self.scan_bwd[rank](torch.flip(seq, dims=[1])), dims=[1])
        return self.scan_fuse[rank](torch.cat([y_fwd, y_bwd], dim=-1)).squeeze(0)

    def _mix(self, x, topo, rank):
        z_h = self.harmonic[rank](x)
        z_t = self.topo_proj[rank](topo)
        z_s = self._scan(topo if self.use_inter_rank else x, rank) if self.use_bimamba else self.sum_mlp[rank](x + z_t)
        gates = torch.softmax(self.gate[rank](torch.cat([z_h, z_s, z_t], dim=-1)), dim=-1)
        z = gates[:, 0:1] * z_h + gates[:, 1:2] * z_s + gates[:, 2:3] * z_t
        z = self.dropout(self.out_proj[rank](z))
        if self.use_residual_ffn:
            out = x + z
            out = out + self.ffn[rank](self.ffn_norm[rank](out))
            return out
        return self.residual_replacement[rank](torch.cat([x, z], dim=-1))

    def forward(self, x_all, laplacian_all, incidence_all):
        x0, x1, x2 = x_all
        b1, b2 = incidence_all
        l0, l1d, l1u, l2 = laplacian_all

        if self.use_inter_rank:
            x1_to_0 = sparse_mm_or_zero(b1, x1, rows=x0.size(0))
            x0_to_1 = sparse_mm_or_zero(b1.transpose(0, 1) if isinstance(b1, torch.Tensor) else None, x0, rows=x1.size(0))
            x2_to_1 = sparse_mm_or_zero(b2, x2, rows=x1.size(0))
            x1_to_2 = sparse_mm_or_zero(b2.transpose(0, 1) if isinstance(b2, torch.Tensor) else None, x1, rows=x2.size(0))
        else:
            x1_to_0 = self.cross_replace[0](x0)
            x1_repl = self.cross_replace[1](x1)
            x0_to_1, x2_to_1 = x1_repl.chunk(2, dim=-1)
            x1_to_2 = self.cross_replace[2](x2) if x2.numel() else x2

        h0 = self.pre[0](torch.cat([x0, x1_to_0], dim=-1))
        h1 = self.pre[1](torch.cat([x1, x0_to_1, x2_to_1], dim=-1))
        h2 = self.pre[2](torch.cat([x2, x1_to_2], dim=-1)) if x2.numel() else x2.new_zeros((0, x2.size(-1)))

        topo0 = sparse_mm_or_zero(l0, h0, rows=h0.size(0)) if self.use_inter_rank else self.topo_replace[0](h0)
        topo1 = sparse_mm_or_zero(l1d, h1, rows=h1.size(0)) + sparse_mm_or_zero(l1u, h1, rows=h1.size(0)) if self.use_inter_rank else self.topo_replace[1](h1)
        topo2 = sparse_mm_or_zero(l2, h2, rows=h2.size(0)) if self.use_inter_rank and h2.numel() else (self.topo_replace[2](h2) if h2.numel() else torch.zeros_like(h2))

        return self._mix(h0, topo0, 0), self._mix(h1, topo1, 1), self._mix(h2, topo2, 2) if h2.numel() else h2


class SMambaAblation(nn.Module):
    def __init__(
        self,
        in_channels_all,
        hidden_channels_all,
        conv_order,
        sc_order,
        aggr_norm=False,
        update_func=None,
        n_layers=1,
        ffn_mult=4,
        dropout=0.1,
        expand=2,
        max_drop_path=0.1,
        ordering="canonical",
        variant="full",
    ):
        super().__init__()
        self.out_channels = hidden_channels_all[0]
        self.in_linear_0 = nn.Linear(in_channels_all[0], hidden_channels_all[0])
        self.in_linear_1 = nn.Linear(in_channels_all[1], hidden_channels_all[1])
        self.in_linear_2 = nn.Linear(in_channels_all[2], hidden_channels_all[2])
        channels = hidden_channels_all[0]
        self.layers = nn.ModuleList(
            [
                SimplicialAblationLayer(
                    channels,
                    sc_order=sc_order,
                    expand=expand,
                    dropout=dropout,
                    ffn_mult=ffn_mult,
                    variant=variant,
                )
                for _ in range(n_layers)
            ]
        )

    def _parse_wrapper_inputs(self, features, incidences, adjacencies):
        x0, x1, x2 = features["rank_0"], features["rank_1"], features["rank_2"]
        b1 = incidences["rank_1"]
        b2 = incidences["rank_2"]
        l0 = adjacencies["rank_0"]
        l1 = adjacencies["rank_1"]
        l2 = adjacencies["rank_2"]
        return (x0, x1, x2), (l0, l1, l1, l2), (b1, b2)

    def forward(self, features, incidences=None, adjacencies=None):
        x_all, laplacian_all, incidence_all = self._parse_wrapper_inputs(features, incidences, adjacencies)
        device = x_all[0].device
        laplacian_all = tuple(matrix.to(device) if isinstance(matrix, torch.Tensor) else matrix for matrix in laplacian_all)
        incidence_all = tuple(matrix.to(device) if isinstance(matrix, torch.Tensor) else matrix for matrix in incidence_all)
        x_all = (self.in_linear_0(x_all[0]), self.in_linear_1(x_all[1]), self.in_linear_2(x_all[2]))
        for layer in self.layers:
            x_all = layer(x_all, laplacian_all, incidence_all)
        return {"rank_0": x_all[0], "rank_1": x_all[1], "rank_2": x_all[2]}
