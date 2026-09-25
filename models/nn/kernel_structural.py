import math

import torch
import torch.nn.functional as F


class EquivariantStateMix(torch.nn.Module):
    """Selective global state mixing for unordered cells.

    The state is reduced over the cell axis and is therefore permutation
    invariant. Combining it pointwise with every cell gives an equivariant
    replacement for sequence models over arbitrary node/cell IDs.
    """

    def __init__(self, channels, hidden_channels=None, dropout=0.0):
        super().__init__()
        hidden_channels = hidden_channels or 2 * channels
        self.norm = torch.nn.LayerNorm(channels)
        self.state_proj = torch.nn.Sequential(
            torch.nn.Linear(channels, hidden_channels),
            torch.nn.SiLU(),
            torch.nn.Linear(hidden_channels, channels),
        )
        self.input_proj = torch.nn.Linear(channels, channels, bias=False)
        self.gate = torch.nn.Sequential(
            torch.nn.Linear(2 * channels, channels),
            torch.nn.Sigmoid(),
        )
        self.out_proj = torch.nn.Sequential(
            torch.nn.Linear(channels, channels),
            torch.nn.GELU(),
            torch.nn.Dropout(dropout),
            torch.nn.Linear(channels, channels),
        )

    def forward(self, x):
        if x.numel() == 0:
            return x
        x_norm = self.norm(x)
        state = self.state_proj(x_norm).mean(dim=-2, keepdim=True)
        state = state.expand_as(x_norm)
        gate = self.gate(torch.cat([x_norm, state], dim=-1))
        return self.out_proj(
            gate * self.input_proj(x_norm) + (1.0 - gate) * state
        )


def scatter_add(values, index, dim_size):
    out = values.new_zeros((dim_size,) + values.shape[1:])
    out.index_add_(0, index, values)
    return out


def degree(index, num_nodes, dtype):
    out = torch.zeros(num_nodes, device=index.device, dtype=dtype)
    out.index_add_(0, index, torch.ones(index.numel(), device=index.device, dtype=dtype))
    return out


def _canonical_feature_map_name(name):
    aliases = {
        "elu": "elu_plus_one",
        "elu+1": "elu_plus_one",
        "positive_elu": "elu_plus_one",
        "gaussian": "rff_gaussian",
        "laplacian": "rff_laplacian",
        "positive_orthogonal_rf": "porf",
        "orthogonal": "porf",
    }
    return aliases.get(str(name).lower(), str(name).lower())


class KernelStructuralMix(torch.nn.Module):
    """Index-free kernel structural neighbourhood mixer.

    This follows the verified EGSSM GraphKernelSSMBlock pattern: the mixing
    edge coefficient is structural_gate * selective_delta and the content term
    is phi(q_dst)^T phi(k_src), so the local mixing matrix factorizes as a
    structural kernel SSM.  In addition to the normalized response, this module
    keeps the uncontracted z mass required by CCMamba-K.
    """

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
    ):
        super().__init__()
        self.channels = channels
        self.kernel_dim = kernel_dim or channels
        self.residual_scale = residual_scale
        self.aggregate_mode = str(aggregate_mode).lower()
        self.feature_map = _canonical_feature_map_name(feature_map)

        valid_aggregate_modes = {"unnormalized", "normalized", "remove_z"}
        if self.aggregate_mode not in valid_aggregate_modes:
            raise ValueError(
                f"aggregate_mode={aggregate_mode!r} is not supported; "
                f"choose one of {sorted(valid_aggregate_modes)}"
            )
        valid_feature_maps = {
            "elu_plus_one",
            "relu",
            "identity",
            "rff_gaussian",
            "rff_laplacian",
            "porf",
        }
        if self.feature_map not in valid_feature_maps:
            raise ValueError(
                f"feature_map={feature_map!r} is not supported; "
                f"choose one of {sorted(valid_feature_maps)}"
            )

        self.norm = torch.nn.LayerNorm(channels) if use_layernorm else torch.nn.Identity()
        self.q_proj = torch.nn.Linear(channels, self.kernel_dim, bias=False)
        self.k_proj = torch.nn.Linear(channels, self.kernel_dim, bias=False)
        self.v_proj = torch.nn.Linear(channels, channels, bias=False)
        omega = self._init_random_features(self.feature_map, self.kernel_dim)
        self.register_buffer("omega", omega, persistent=False)
        self.structural_gate = torch.nn.Sequential(
            torch.nn.Linear(3, structural_hidden),
            torch.nn.SiLU(),
            torch.nn.Linear(structural_hidden, 1),
            torch.nn.Sigmoid(),
        )
        self.delta_proj = torch.nn.Sequential(
            torch.nn.Linear(channels + 1, structural_hidden),
            torch.nn.SiLU(),
            torch.nn.Linear(structural_hidden, 1),
            torch.nn.Sigmoid(),
        )
        self.out_proj = torch.nn.Sequential(
            torch.nn.Linear(channels + self.kernel_dim, channels),
            torch.nn.GELU(),
            torch.nn.Dropout(dropout),
            torch.nn.Linear(channels, channels),
        )
        self.dropout = torch.nn.Dropout(dropout)

    @staticmethod
    def _init_random_features(feature_map, kernel_dim):
        if feature_map not in {"rff_gaussian", "rff_laplacian", "porf"}:
            return torch.empty(0)
        if feature_map == "rff_gaussian":
            return torch.randn(kernel_dim, kernel_dim)
        if feature_map == "rff_laplacian":
            u = torch.rand(kernel_dim, kernel_dim).clamp_(1e-4, 1.0 - 1e-4)
            return torch.tan(math.pi * (u - 0.5))
        omega = torch.randn(kernel_dim, kernel_dim)
        q, _ = torch.linalg.qr(omega)
        return q * math.sqrt(float(kernel_dim))

    def apply_feature_map(self, x):
        if self.feature_map == "elu_plus_one":
            return F.elu(x) + 1.0 + 1e-6
        if self.feature_map == "relu":
            return F.relu(x) + 1e-6
        if self.feature_map == "identity":
            return x

        projected = x @ self.omega.to(device=x.device, dtype=x.dtype)
        if self.feature_map in {"rff_gaussian", "rff_laplacian"}:
            scale = math.sqrt(1.0 / float(self.kernel_dim))
            return scale * torch.cat([torch.cos(projected), torch.sin(projected)], dim=-1)[
                ..., : self.kernel_dim
            ]

        # Positive orthogonal random features for a softmax-like positive kernel.
        norm_sq = (x.square().sum(dim=-1, keepdim=True) / 2.0).clamp_max(30.0)
        return torch.exp(projected.clamp(min=-30.0, max=30.0) - norm_sq) / math.sqrt(
            float(self.kernel_dim)
        )

    @staticmethod
    def edge_scalar(edge_index, edge_attr, device, dtype):
        if edge_attr is None:
            return torch.ones(edge_index.size(1), 1, device=device, dtype=dtype)
        if edge_attr.dim() == 1:
            return edge_attr.to(device=device, dtype=dtype).abs().unsqueeze(-1)
        if edge_attr.size(-1) == 1:
            return edge_attr.to(device=device, dtype=dtype).abs()
        return torch.ones(edge_index.size(1), 1, device=device, dtype=dtype)

    def forward(self, x, edge_index, edge_attr=None):
        if x.size(0) == 0 or edge_index.numel() == 0:
            return torch.zeros_like(x)

        edge_index = edge_index.to(device=x.device, dtype=torch.long)
        dst, src = edge_index[0], edge_index[1]
        num_nodes = x.size(0)

        x_norm = self.norm(x)
        q = self.apply_feature_map(self.q_proj(x_norm))
        k = self.apply_feature_map(self.k_proj(x_norm))
        v = self.v_proj(x_norm)
        edge_weight = self.edge_scalar(edge_index, edge_attr, x.device, x.dtype)

        deg_dst = degree(dst, num_nodes=num_nodes, dtype=x.dtype)
        deg_src = degree(src, num_nodes=num_nodes, dtype=x.dtype)
        structural_input = torch.cat(
            [
                edge_weight,
                (deg_src[src] + 1.0).rsqrt().unsqueeze(-1),
                (deg_dst[dst] + 1.0).rsqrt().unsqueeze(-1),
            ],
            dim=-1,
        )
        a_struct = self.structural_gate(structural_input)
        a_delta = self.delta_proj(torch.cat([x_norm[dst], edge_weight], dim=-1))
        coeff = a_struct * a_delta

        kernel_score = (q[dst] * k[src]).sum(dim=-1, keepdim=True)
        score = coeff * kernel_score

        response = scatter_add(score * v[src], dst, dim_size=num_nodes)
        z_mass = scatter_add(coeff * k[src], dst, dim_size=num_nodes)
        denominator = (q * z_mass).sum(dim=-1, keepdim=True)
        denominator = torch.where(
            denominator.abs() < 1e-6,
            torch.ones_like(denominator),
            denominator,
        )
        response = response / denominator

        if self.aggregate_mode == "unnormalized":
            z_summary = z_mass
        elif self.aggregate_mode == "normalized":
            coeff_mass = scatter_add(coeff, dst, dim_size=num_nodes).clamp_min(1e-6)
            z_summary = z_mass / coeff_mass
        else:
            z_summary = torch.zeros_like(z_mass)

        return self.out_proj(torch.cat([response, z_summary], dim=-1))


def sparse_matrix_to_edge_index(matrix, device=None, dtype=None):
    if not isinstance(matrix, torch.Tensor):
        return None, None
    if matrix.is_sparse or matrix.is_sparse_csr:
        matrix = matrix.to_sparse_coo().coalesce()
        indices = matrix.indices()
        values = matrix.values()
    else:
        indices = matrix.nonzero(as_tuple=False).t().contiguous()
        values = matrix[indices[0], indices[1]] if indices.numel() else None
    if indices.numel() == 0:
        return indices.to(device=device), None
    mask = indices[0] != indices[1]
    indices = indices[:, mask]
    values = values[mask] if values is not None else None
    if device is not None:
        indices = indices.to(device=device)
        if values is not None:
            values = values.to(device=device)
    if dtype is not None and values is not None:
        values = values.to(dtype=dtype)
    return indices.long(), values
