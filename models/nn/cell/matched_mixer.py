"""Cell-domain matched mixer ablations."""

import torch
from torch import nn

from models.nn.incidence_mixer import make_incidence_mixer


class MatchedCellMixerLayer(nn.Module):
    def __init__(
        self,
        channels,
        mixer_type="ccmamba_k",
        dropout=0.1,
        kernel_dim=None,
        structural_hidden=64,
        residual_scale=0.5,
        aggregate_mode="unnormalized",
        feature_map="elu_plus_one",
        use_layernorm=True,
    ):
        super().__init__()
        mixer_kwargs = dict(
            kernel_dim=kernel_dim,
            structural_hidden=structural_hidden,
            dropout=dropout,
            residual_scale=residual_scale,
            aggregate_mode=aggregate_mode,
            feature_map=feature_map,
            use_layernorm=use_layernorm,
        )
        self.down = make_incidence_mixer(mixer_type, channels, **mixer_kwargs)
        self.up = make_incidence_mixer(mixer_type, channels, **mixer_kwargs)
        self.har = nn.Sequential(
            nn.LayerNorm(channels) if use_layernorm else nn.Identity(),
            nn.Linear(channels, 2 * channels),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(2 * channels, channels),
        )
        self.gate = nn.Linear(3 * channels, 3)
        self.out = nn.Linear(channels, channels)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, Ld=None, Lu=None):
        z_h = self.har(x)
        z_s = self.up(x, Lu)
        z_i = self.down(x, Ld)
        gates = torch.softmax(self.gate(torch.cat([z_h, z_s, z_i], dim=-1)), dim=-1)
        z = gates[:, 0:1] * z_h + gates[:, 1:2] * z_s + gates[:, 2:3] * z_i
        return x + self.dropout(self.out(z))


class MatchedCellMixer(nn.Module):
    def __init__(
        self,
        in_channels,
        n_layers=4,
        mixer_type="ccmamba_k",
        dropout=0.1,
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
                MatchedCellMixerLayer(
                    in_channels,
                    mixer_type=mixer_type,
                    dropout=dropout,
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
        self.norm = nn.LayerNorm(in_channels) if use_layernorm else nn.Identity()

    def forward(self, x, Ld=None, Lu=None):
        for layer in self.layers:
            x = layer(x, Ld=Ld, Lu=Lu)
        return self.norm(x)
