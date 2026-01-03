"""
Mamba-based Convolutional Cell Convolutional Network (CCCN-Mamba)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from mamba_ssm import Mamba


class CCMamba(nn.Module):
    def __init__(self, in_channels, n_layers=4, dropout=0.1):
        super().__init__()

        self.layers = nn.ModuleList([
            CCMambaLayer(in_channels)
            for _ in range(n_layers)
        ])

        self.norm_out = nn.LayerNorm(in_channels)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, Ld=None, Lu=None):
        for layer in self.layers:
            x = layer(x, Lu, Ld)

        x = self.norm_out(x)
        return x




class CCMambaLayer(nn.Module):
    def __init__(self, F):
        super().__init__()

        # Normalization
        self.norm_h = nn.LayerNorm(F)
        self.norm_s = nn.LayerNorm(F)
        self.norm_i = nn.LayerNorm(F)

        # Harmonic branch (MLP)
        self.har = nn.Sequential(
            nn.Linear(F, F * 2),
            nn.GELU(),
            nn.Linear(F * 2, F)
        )

        # Mamba branches
        self.sol_mamba = Mamba(
            d_model=F,
            d_state=16,
            d_conv=4,
            expand=2
        )

        self.irr_mamba = Mamba(
            d_model=F,
            d_state=16,
            d_conv=4,
            expand=2
        )

        # Gated fusion
        self.gate = nn.Linear(F * 3, 3)

        # Output projection
        self.out_proj = nn.Linear(F, F)

        self.dropout = nn.Dropout(0.1)

    def forward(self, x, Lu=None, Ld=None):
        squeeze = False
        if x.dim() == 2:
            x = x.unsqueeze(0)
            squeeze = True

        # Branches
        z_h = self.har(self.norm_h(x))
        z_s = self.sol_mamba(self.norm_s(x))
        z_i = self.irr_mamba(self.norm_i(x))

        # Gated fusion
        gates = torch.softmax(
            self.gate(torch.cat([z_h, z_s, z_i], dim=-1)),
            dim=-1
        )

        z = (
            gates[..., 0:1] * z_h +
            gates[..., 1:2] * z_s +
            gates[..., 2:3] * z_i
        )

        z = self.dropout(self.out_proj(z))

        # Residual
        out = x + z

        if squeeze:
            out = out.squeeze(0)

        return out

