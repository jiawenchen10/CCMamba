"""Simplicial-domain matched mixer ablations."""

import torch
from torch import nn

from models.nn.incidence_mixer import make_incidence_mixer


class MatchedSimplicialMixerLayer(nn.Module):
    max_rank = 2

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
        self.mix0 = make_incidence_mixer(mixer_type, channels, **mixer_kwargs)
        self.mix1_down = make_incidence_mixer(mixer_type, channels, **mixer_kwargs)
        self.mix1_up = make_incidence_mixer(mixer_type, channels, **mixer_kwargs)
        self.mix2 = make_incidence_mixer(mixer_type, channels, **mixer_kwargs)
        self.norm0 = nn.LayerNorm(channels) if use_layernorm else nn.Identity()
        self.norm1 = nn.LayerNorm(channels) if use_layernorm else nn.Identity()
        self.norm2 = nn.LayerNorm(channels) if use_layernorm else nn.Identity()
        self.ff0 = self._ff(channels, dropout)
        self.ff1 = self._ff(channels, dropout)
        self.ff2 = self._ff(channels, dropout)
        self.dropout = nn.Dropout(dropout)

    @staticmethod
    def _ff(channels, dropout):
        return nn.Sequential(
            nn.Linear(channels, 2 * channels),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(2 * channels, channels),
        )

    @staticmethod
    def _safe_mm(matrix, x, out_rows):
        if not isinstance(matrix, torch.Tensor):
            return x.new_zeros((out_rows, x.size(-1)))
        if matrix.is_sparse or matrix.is_sparse_csr:
            return torch.sparse.mm(matrix, x)
        return matrix @ x

    def forward(self, x_all, laplacian_all, incidence_all):
        x0, x1, x2 = x_all
        L0, L1d, L1u, L2 = laplacian_all
        b1, b2 = incidence_all

        h0 = x0 + self.mix0(x0, L0)
        if isinstance(b1, torch.Tensor):
            h0 = h0 + self._safe_mm(b1, x1, x0.size(0))
        h0 = h0 + self.dropout(self.ff0(self.norm0(h0)))

        h1 = x1 + self.mix1_down(x1, L1d) + self.mix1_up(x1, L1u)
        if isinstance(b2, torch.Tensor) and x2.numel() > 0:
            h1 = h1 + self._safe_mm(b2, x2, x1.size(0))
        h1 = h1 + self.dropout(self.ff1(self.norm1(h1)))

        if x2.numel() == 0:
            h2 = x2
        else:
            h2 = x2 + self.mix2(x2, L2)
            h2 = h2 + self.dropout(self.ff2(self.norm2(h2)))
        return h0, h1, h2


class MatchedSimplicialMixer(nn.Module):
    def __init__(
        self,
        in_channels_all,
        hidden_channels_all,
        conv_order=1,
        sc_order=2,
        n_layers=1,
        mixer_type="ccmamba_k",
        dropout=0.1,
        kernel_dim=None,
        structural_hidden=64,
        residual_scale=0.5,
        aggregate_mode="unnormalized",
        feature_map="elu_plus_one",
        use_layernorm=True,
        **_,
    ):
        super().__init__()
        channels = hidden_channels_all[0]
        self.in_linear_0 = nn.Linear(in_channels_all[0], channels)
        self.in_linear_1 = nn.Linear(in_channels_all[1], channels)
        self.in_linear_2 = nn.Linear(in_channels_all[2], channels)
        self.layers = nn.ModuleList(
            [
                MatchedSimplicialMixerLayer(
                    channels,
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
        self.norm0 = nn.LayerNorm(channels) if use_layernorm else nn.Identity()
        self.norm1 = nn.LayerNorm(channels) if use_layernorm else nn.Identity()
        self.norm2 = nn.LayerNorm(channels) if use_layernorm else nn.Identity()

    def _parse_wrapper_inputs(self, features, incidences, adjacencies):
        if isinstance(features, dict):
            x_0 = features.get("rank_0")
            x_1 = features.get("rank_1")
            x_2 = features.get("rank_2")
        else:
            x_0, x_1, x_2 = features

        if isinstance(incidences, dict):
            b1 = incidences.get("rank_1")
            b2 = incidences.get("rank_2")
        else:
            b1, b2 = incidences

        if isinstance(adjacencies, dict):
            L0 = adjacencies.get("rank_0")
            r1 = adjacencies.get("rank_1")
            L1d = r1.get("down", r1.get("lower")) if isinstance(r1, dict) else r1
            L1u = r1.get("up", r1.get("upper")) if isinstance(r1, dict) else r1
            L2 = adjacencies.get("rank_2")
        else:
            L0, L1d, L1u, L2 = adjacencies
        return (x_0, x_1, x_2), (L0, L1d, L1u, L2), (b1, b2)

    def forward(self, features, incidences=None, adjacencies=None):
        x_all, laplacian_all, incidence_all = self._parse_wrapper_inputs(
            features, incidences, adjacencies
        )
        device = x_all[0].device
        laplacian_all = tuple(
            x.to(device) if isinstance(x, torch.Tensor) else x for x in laplacian_all
        )
        incidence_all = tuple(
            x.to(device) if isinstance(x, torch.Tensor) else x for x in incidence_all
        )
        x_all = (
            self.in_linear_0(x_all[0]),
            self.in_linear_1(x_all[1]),
            self.in_linear_2(x_all[2]),
        )
        for layer in self.layers:
            x_all = layer(x_all, laplacian_all, incidence_all)
        return {
            "rank_0": self.norm0(x_all[0]),
            "rank_1": self.norm1(x_all[1]),
            "rank_2": self.norm2(x_all[2]),
        }
