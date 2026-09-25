import torch
import torch.nn as nn
from mamba_ssm import Mamba

from models.nn.cell.ccmambas import get_ordering_perm
from models.nn.kernel_structural import KernelStructuralMix, sparse_matrix_to_edge_index


class CCMambaKLayer(nn.Module):
    def __init__(
        self,
        channels,
        d_state=16,
        d_conv=4,
        expand=2,
        dropout=0.1,
        ordering="bfs",
        kernel_dim=None,
        structural_hidden=64,
        residual_scale=0.5,
        aggregate_mode="unnormalized",
        feature_map="elu_plus_one",
        use_layernorm=True,
    ):
        super().__init__()
        self.ordering = ordering
        self.kernel_down = KernelStructuralMix(
            channels,
            kernel_dim=kernel_dim,
            structural_hidden=structural_hidden,
            dropout=dropout,
            residual_scale=residual_scale,
            aggregate_mode=aggregate_mode,
            feature_map=feature_map,
            use_layernorm=use_layernorm,
        )
        self.kernel_up = KernelStructuralMix(
            channels,
            kernel_dim=kernel_dim,
            structural_hidden=structural_hidden,
            dropout=dropout,
            residual_scale=residual_scale,
            aggregate_mode=aggregate_mode,
            feature_map=feature_map,
            use_layernorm=use_layernorm,
        )
        self.har = nn.Sequential(
            nn.LayerNorm(channels) if use_layernorm else nn.Identity(),
            nn.Linear(channels, channels * 2),
            nn.GELU(),
            nn.Linear(channels * 2, channels),
        )
        self.norm_s = nn.LayerNorm(channels) if use_layernorm else nn.Identity()
        self.norm_i = nn.LayerNorm(channels) if use_layernorm else nn.Identity()
        self.sol_mamba = Mamba(
            d_model=channels, d_state=d_state, d_conv=d_conv, expand=expand
        )
        self.irr_mamba = Mamba(
            d_model=channels, d_state=d_state, d_conv=d_conv, expand=expand
        )
        self.gate = nn.Linear(channels * 3, 3)
        self.out_proj = nn.Linear(channels, channels)
        self.dropout = nn.Dropout(dropout)

    def _mamba_with_order(self, x, mamba_block, matrix):
        if self.ordering == "canonical" or matrix is None:
            return mamba_block(x)
        perm, perm_inv = get_ordering_perm(x, self.ordering, matrix)
        out = mamba_block(x[:, perm, :])
        return out[:, perm_inv, :]

    def _kernel_from_matrix(self, x, matrix, kernel):
        edge_index, edge_attr = sparse_matrix_to_edge_index(
            matrix, device=x.device, dtype=x.dtype
        )
        if edge_index is None or edge_index.numel() == 0:
            return torch.zeros_like(x)
        return kernel(x, edge_index, edge_attr)

    def forward(self, x, Lu=None, Ld=None):
        squeeze = x.dim() == 2
        if squeeze:
            x = x.unsqueeze(0)

        x_2d = x.squeeze(0)
        z_h = self.har(x)
        z_s0 = self._kernel_from_matrix(x_2d, Lu, self.kernel_up).unsqueeze(0)
        z_i0 = self._kernel_from_matrix(x_2d, Ld, self.kernel_down).unsqueeze(0)
        z_s = self._mamba_with_order(self.norm_s(x + z_s0), self.sol_mamba, Lu)
        z_i = self._mamba_with_order(self.norm_i(x + z_i0), self.irr_mamba, Ld)

        gates = torch.softmax(self.gate(torch.cat([z_h, z_s, z_i], dim=-1)), dim=-1)
        z = gates[..., 0:1] * z_h + gates[..., 1:2] * z_s + gates[..., 2:3] * z_i
        out = x + self.dropout(self.out_proj(z))
        return out.squeeze(0) if squeeze else out


class CCMambaK(nn.Module):
    def __init__(
        self,
        in_channels,
        n_layers=4,
        dropout=0.1,
        d_state=16,
        d_conv=4,
        expand=2,
        ordering="bfs",
        kernel_dim=None,
        structural_hidden=64,
        residual_scale=0.5,
        aggregate_mode="unnormalized",
        feature_map="elu_plus_one",
        use_layernorm=True,
    ):
        super().__init__()
        self.layers = nn.ModuleList(
            [
                CCMambaKLayer(
                    in_channels,
                    d_state=d_state,
                    d_conv=d_conv,
                    expand=expand,
                    dropout=dropout,
                    ordering=ordering,
                    kernel_dim=kernel_dim,
                    structural_hidden=structural_hidden,
                    residual_scale=residual_scale,
                    aggregate_mode=aggregate_mode,
                    feature_map=feature_map,
                    use_layernorm=use_layernorm,
                )
                for _ in range(n_layers)
            ]
        )
        self.norm_out = nn.LayerNorm(in_channels) if use_layernorm else nn.Identity()

    def forward(self, x, Ld=None, Lu=None):
        for layer in self.layers:
            x = layer(x, Lu=Lu, Ld=Ld)
        return self.norm_out(x)
