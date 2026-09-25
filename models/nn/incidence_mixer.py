"""Matched equivariant intra-rank mixers for incidence-defined neighborhoods."""

import math

import torch
import torch.nn.functional as F

from models.nn.kernel_structural import (
    EquivariantStateMix,
    KernelStructuralMix,
    sparse_matrix_to_edge_index,
)


def scatter_add(values, index, dim_size):
    out = values.new_zeros((dim_size,) + values.shape[1:])
    out.index_add_(0, index, values)
    return out


def _edge_index_from_matrix(matrix, x):
    edge_index, edge_attr = sparse_matrix_to_edge_index(
        matrix, device=x.device, dtype=x.dtype
    )
    if edge_index is None or edge_index.numel() == 0:
        return None, None
    return edge_index, edge_attr


def _group_softmax(logits, index, dim_size):
    out = torch.zeros_like(logits)
    for node in torch.unique(index):
        mask = index == node
        out[mask] = torch.softmax(logits[mask], dim=0)
    return out


class IncidenceMPMix(torch.nn.Module):
    """Degree-normalized incidence message passing."""

    def __init__(self, channels, dropout=0.0, use_layernorm=True, **_):
        super().__init__()
        self.norm = torch.nn.LayerNorm(channels) if use_layernorm else torch.nn.Identity()
        self.msg = torch.nn.Linear(channels, channels, bias=False)
        self.out = torch.nn.Sequential(
            torch.nn.Linear(channels, 2 * channels),
            torch.nn.GELU(),
            torch.nn.Dropout(dropout),
            torch.nn.Linear(2 * channels, channels),
        )

    def forward(self, x, matrix):
        edge_index, edge_attr = _edge_index_from_matrix(matrix, x)
        if edge_index is None:
            return torch.zeros_like(x)
        dst, src = edge_index[0], edge_index[1]
        weight = torch.ones(dst.numel(), 1, device=x.device, dtype=x.dtype)
        if edge_attr is not None:
            weight = edge_attr.abs().reshape(-1, 1).to(device=x.device, dtype=x.dtype)
        msg = weight * self.msg(self.norm(x))[src]
        denom = scatter_add(weight, dst, x.size(0)).clamp_min(1e-6)
        return self.out(scatter_add(msg, dst, x.size(0)) / denom)


class GatedIncidenceMPMix(torch.nn.Module):
    """Incidence message passing with a pointwise input/message gate."""

    def __init__(self, channels, dropout=0.0, use_layernorm=True, **_):
        super().__init__()
        self.norm = torch.nn.LayerNorm(channels) if use_layernorm else torch.nn.Identity()
        self.msg = torch.nn.Linear(channels, channels, bias=False)
        self.gate = torch.nn.Linear(2 * channels, channels)
        self.out = torch.nn.Sequential(
            torch.nn.Linear(channels, 2 * channels),
            torch.nn.GELU(),
            torch.nn.Dropout(dropout),
            torch.nn.Linear(2 * channels, channels),
        )

    def forward(self, x, matrix):
        edge_index, edge_attr = _edge_index_from_matrix(matrix, x)
        if edge_index is None:
            return torch.zeros_like(x)
        dst, src = edge_index[0], edge_index[1]
        x_norm = self.norm(x)
        weight = torch.ones(dst.numel(), 1, device=x.device, dtype=x.dtype)
        if edge_attr is not None:
            weight = edge_attr.abs().reshape(-1, 1).to(device=x.device, dtype=x.dtype)
        msg = weight * self.msg(x_norm)[src]
        denom = scatter_add(weight, dst, x.size(0)).clamp_min(1e-6)
        aggregate = scatter_add(msg, dst, x.size(0)) / denom
        gate = torch.sigmoid(self.gate(torch.cat([x_norm, aggregate], dim=-1)))
        return self.out(gate * aggregate + (1.0 - gate) * x_norm)


class IncidenceSoftmaxMix(torch.nn.Module):
    """Content attention over incidence neighborhoods with row-wise softmax."""

    def __init__(self, channels, dropout=0.0, use_layernorm=True, **_):
        super().__init__()
        self.norm = torch.nn.LayerNorm(channels) if use_layernorm else torch.nn.Identity()
        self.q = torch.nn.Linear(channels, channels, bias=False)
        self.k = torch.nn.Linear(channels, channels, bias=False)
        self.v = torch.nn.Linear(channels, channels, bias=False)
        self.out = torch.nn.Sequential(
            torch.nn.Linear(channels, 2 * channels),
            torch.nn.GELU(),
            torch.nn.Dropout(dropout),
            torch.nn.Linear(2 * channels, channels),
        )

    def forward(self, x, matrix):
        edge_index, edge_attr = _edge_index_from_matrix(matrix, x)
        if edge_index is None:
            return torch.zeros_like(x)
        dst, src = edge_index[0], edge_index[1]
        x_norm = self.norm(x)
        logits = (self.q(x_norm)[dst] * self.k(x_norm)[src]).sum(dim=-1)
        logits = logits / math.sqrt(float(x.size(-1)))
        if edge_attr is not None:
            edge_bias = edge_attr.abs().reshape(-1).to(device=x.device, dtype=x.dtype)
            logits = logits + edge_bias.clamp_min(1e-12).log().clamp_min(-20.0)
        alpha = _group_softmax(logits, dst, x.size(0)).unsqueeze(-1)
        return self.out(scatter_add(alpha * self.v(x_norm)[src], dst, x.size(0)))


class IncidenceKernelAttentionMix(torch.nn.Module):
    """Linearized positive-kernel attention over incidence neighborhoods."""

    def __init__(self, channels, kernel_dim=None, dropout=0.0, use_layernorm=True, **_):
        super().__init__()
        self.kernel_dim = kernel_dim or channels
        self.norm = torch.nn.LayerNorm(channels) if use_layernorm else torch.nn.Identity()
        self.q = torch.nn.Linear(channels, self.kernel_dim, bias=False)
        self.k = torch.nn.Linear(channels, self.kernel_dim, bias=False)
        self.v = torch.nn.Linear(channels, channels, bias=False)
        self.out = torch.nn.Sequential(
            torch.nn.Linear(channels + self.kernel_dim, 2 * channels),
            torch.nn.GELU(),
            torch.nn.Dropout(dropout),
            torch.nn.Linear(2 * channels, channels),
        )

    @staticmethod
    def phi(x):
        return F.elu(x) + 1.0 + 1e-6

    def forward(self, x, matrix):
        edge_index, edge_attr = _edge_index_from_matrix(matrix, x)
        if edge_index is None:
            return torch.zeros_like(x)
        dst, src = edge_index[0], edge_index[1]
        x_norm = self.norm(x)
        q = self.phi(self.q(x_norm))
        k = self.phi(self.k(x_norm))
        v = self.v(x_norm)
        weight = torch.ones(dst.numel(), 1, device=x.device, dtype=x.dtype)
        if edge_attr is not None:
            weight = edge_attr.abs().reshape(-1, 1).to(device=x.device, dtype=x.dtype)
        score = weight * (q[dst] * k[src]).sum(dim=-1, keepdim=True)
        response = scatter_add(score * v[src], dst, x.size(0))
        z_mass = scatter_add(weight * k[src], dst, x.size(0))
        denom = (q * z_mass).sum(dim=-1, keepdim=True).clamp_min(1e-6)
        return self.out(torch.cat([response / denom, z_mass], dim=-1))


class CCMambaKEquivariantMix(torch.nn.Module):
    """CCMamba-K matched mixer: kernel structural update plus state mixing."""

    def __init__(
        self,
        channels,
        kernel_dim=None,
        structural_hidden=64,
        dropout=0.0,
        residual_scale=0.5,
        aggregate_mode="unnormalized",
        feature_map="elu_plus_one",
        use_layernorm=True,
        **_,
    ):
        super().__init__()
        self.kernel = KernelStructuralMix(
            channels,
            kernel_dim=kernel_dim,
            structural_hidden=structural_hidden,
            dropout=dropout,
            residual_scale=residual_scale,
            aggregate_mode=aggregate_mode,
            feature_map=feature_map,
            use_layernorm=use_layernorm,
        )
        self.state = EquivariantStateMix(channels, dropout=dropout)
        self.residual_scale = residual_scale

    def forward(self, x, matrix):
        edge_index, edge_attr = _edge_index_from_matrix(matrix, x)
        if edge_index is None:
            mixed = torch.zeros_like(x)
        else:
            mixed = self.kernel(x, edge_index, edge_attr)
        return mixed + self.residual_scale * self.state(x + mixed)


def make_incidence_mixer(mixer_type, channels, **kwargs):
    key = str(mixer_type).lower().replace("-", "_")
    if key in {"incidence_mp", "mp", "message_passing"}:
        return IncidenceMPMix(channels, **kwargs)
    if key in {"gated_incidence_mp", "gated_mp", "gated_message_passing"}:
        return GatedIncidenceMPMix(channels, **kwargs)
    if key in {"incidence_softmax", "softmax", "attention"}:
        return IncidenceSoftmaxMix(channels, **kwargs)
    if key in {"incidence_kernel_attn", "kernel_attn", "kernel_attention"}:
        return IncidenceKernelAttentionMix(channels, **kwargs)
    if key in {"ccmamba_k", "ccmambak", "kernel_state"}:
        return CCMambaKEquivariantMix(channels, **kwargs)
    raise ValueError(f"Unknown matched mixer type: {mixer_type}")
