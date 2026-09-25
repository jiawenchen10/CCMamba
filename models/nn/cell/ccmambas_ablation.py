"""Ablation-only CCMamba-S cellular variants.

This module intentionally copies the cellular CCMamba-S pathway into a separate
file so component ablations do not modify the main experiment implementation.
"""

from collections import deque

import torch
import torch.nn as nn
from mamba_ssm import Mamba


def bfs_ordering_from_laplacian(L_matrix, device, threshold=1e-6):
    if L_matrix is None:
        raise ValueError("L_matrix is required for bfs ordering")

    if L_matrix.is_sparse:
        L_coo = L_matrix.coalesce()
        indices = L_coo.indices()
        values = L_coo.values()
        diag_mask = indices[0] == indices[1]
        n_nodes = L_matrix.size(0)
        diag = torch.zeros(n_nodes, device=device)
        if diag_mask.any():
            diag[indices[0][diag_mask]] = values[diag_mask].to(device)
        off_mask = (~diag_mask) & (values.abs() > threshold)
        rows = indices[0][off_mask].tolist()
        cols = indices[1][off_mask].tolist()
    else:
        n_nodes = L_matrix.size(0)
        diag = L_matrix.diagonal().to(device)
        mask = L_matrix.abs() > threshold
        mask.fill_diagonal_(False)
        rc = mask.nonzero(as_tuple=False)
        rows = rc[:, 0].tolist()
        cols = rc[:, 1].tolist()

    adj = [[] for _ in range(n_nodes)]
    for row, col in zip(rows, cols):
        adj[row].append(col)

    diag_list = diag.detach().cpu().tolist()
    visited = [False] * n_nodes
    order = []

    def bfs_from(start):
        queue = deque([start])
        visited[start] = True
        while queue:
            node = queue.popleft()
            order.append(node)
            neighbors = sorted(
                [nb for nb in adj[node] if not visited[nb]],
                key=lambda value: diag_list[value],
                reverse=True,
            )
            for nb in neighbors:
                visited[nb] = True
                queue.append(nb)

    bfs_from(max(range(n_nodes), key=lambda value: diag_list[value]))
    while len(order) < n_nodes:
        unvisited = [value for value in range(n_nodes) if not visited[value]]
        if not unvisited:
            break
        bfs_from(max(unvisited, key=lambda value: diag_list[value]))

    return torch.tensor(order, dtype=torch.long, device=device)


def get_ordering_perm(x, strategy="canonical", L_matrix=None):
    x_2d = x.squeeze(0) if x.dim() == 3 else x
    length = x_2d.size(0)
    device = x_2d.device

    if strategy == "canonical" or L_matrix is None:
        perm = torch.arange(length, device=device)
    elif strategy == "norm_desc":
        perm = x_2d.detach().norm(dim=-1).argsort(descending=True)
    elif strategy == "norm_asc":
        perm = x_2d.detach().norm(dim=-1).argsort(descending=False)
    elif strategy == "reverse":
        perm = torch.arange(length - 1, -1, -1, device=device)
    elif strategy == "random":
        perm = torch.randperm(length, device=device)
    elif strategy == "degree":
        diag = (L_matrix.to_dense() if L_matrix.is_sparse else L_matrix).diagonal()
        perm = diag.argsort(descending=True)
    elif strategy == "bfs":
        perm = bfs_ordering_from_laplacian(L_matrix, device)
    else:
        raise ValueError(f"Unknown ordering strategy: {strategy}")
    return perm, perm.argsort()


def sparse_mm_or_zero(matrix, x):
    if matrix is None:
        return torch.zeros_like(x)
    if matrix.is_sparse:
        return torch.sparse.mm(matrix.coalesce(), x)
    return matrix @ x


class NonSelectiveScan(nn.Module):
    """Input-independent sequence mixer used for the w/o selection variant."""

    def __init__(self, channels, kernel_size=7, dropout=0.1):
        super().__init__()
        padding = kernel_size // 2
        self.conv = nn.Conv1d(
            channels,
            channels,
            kernel_size=kernel_size,
            padding=padding,
            groups=channels,
        )
        self.proj = nn.Linear(channels, channels)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        y = self.conv(x.transpose(1, 2)).transpose(1, 2)
        return self.dropout(self.proj(y))


class CCMambaAblation(nn.Module):
    def __init__(
        self,
        in_channels,
        n_layers=4,
        dropout=0.1,
        d_state=16,
        d_conv=4,
        expand=2,
        ordering="bfs",
        variant="full",
    ):
        super().__init__()
        self.variant = variant
        self.layers = nn.ModuleList(
            [
                CCMambaAblationLayer(
                    in_channels,
                    dropout=dropout,
                    d_state=d_state,
                    d_conv=d_conv,
                    expand=expand,
                    ordering=ordering,
                    variant=variant,
                )
                for _ in range(n_layers)
            ]
        )
        self.norm_out = nn.LayerNorm(in_channels)

    def forward(self, x, Ld=None, Lu=None):
        for layer in self.layers:
            x = layer(x, Lu=Lu, Ld=Ld)
        return self.norm_out(x)


class CCMambaAblationLayer(nn.Module):
    def __init__(
        self,
        channels,
        dropout=0.1,
        d_state=16,
        d_conv=4,
        expand=2,
        ordering="bfs",
        variant="full",
    ):
        super().__init__()
        self.variant = variant
        self.ordering = ordering
        self.use_bimamba = variant != "no_bimamba"
        self.use_backward = variant != "forward_only"
        self.use_selection = variant != "no_selection"
        self.use_residual_ffn = variant != "no_residual_ffn"

        self.norm_h = nn.LayerNorm(channels)
        self.norm_s = nn.LayerNorm(channels)
        self.norm_t = nn.LayerNorm(channels)
        self.har = nn.Sequential(
            nn.Linear(channels, channels * 2),
            nn.GELU(),
            nn.Linear(channels * 2, channels),
        )

        if self.use_bimamba:
            scan_cls = Mamba if self.use_selection else NonSelectiveScan
            if self.use_selection:
                self.scan_fwd = scan_cls(
                    d_model=channels,
                    d_state=d_state,
                    d_conv=d_conv,
                    expand=expand,
                )
                self.scan_bwd = scan_cls(
                    d_model=channels,
                    d_state=d_state,
                    d_conv=d_conv,
                    expand=expand,
                )
            else:
                self.scan_fwd = scan_cls(channels, dropout=dropout)
                self.scan_bwd = scan_cls(channels, dropout=dropout)
            fuse_in = channels * (2 if self.use_backward else 1)
            self.scan_fuse = nn.Linear(fuse_in, channels)
        else:
            self.sum_mlp = nn.Sequential(
                nn.LayerNorm(channels),
                nn.Linear(channels, channels * 2),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(channels * 2, channels),
            )

        self.topo_proj = nn.Linear(channels, channels)
        self.gate = nn.Linear(channels * 3, 3)
        self.out_proj = nn.Linear(channels, channels)
        self.dropout = nn.Dropout(dropout)
        self.ffn_norm = nn.LayerNorm(channels)
        self.ffn = nn.Sequential(
            nn.Linear(channels, channels * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(channels * 2, channels),
            nn.Dropout(dropout),
        )
        self.residual_replacement = nn.Sequential(
            nn.LayerNorm(channels * 2),
            nn.Linear(channels * 2, channels),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(channels, channels),
        )

    def _ordered_scan(self, x, scan, matrix):
        if self.ordering == "canonical" or matrix is None:
            return scan(x)
        perm, perm_inv = get_ordering_perm(x, self.ordering, matrix)
        out = scan(x[:, perm, :])
        return out[:, perm_inv, :]

    def _scan_branch(self, x, Lu):
        seq = self.norm_s(x)
        y_fwd = self._ordered_scan(seq, self.scan_fwd, Lu)
        if not self.use_backward:
            return self.scan_fuse(y_fwd)
        rev = torch.flip(seq, dims=[1])
        y_bwd = torch.flip(self.scan_bwd(rev), dims=[1])
        return self.scan_fuse(torch.cat([y_fwd, y_bwd], dim=-1))

    def _topology_branch(self, x, Lu, Ld):
        x_2d = x.squeeze(0)
        topo = sparse_mm_or_zero(Lu, x_2d) + sparse_mm_or_zero(Ld, x_2d)
        return self.topo_proj(self.norm_t(topo.unsqueeze(0)))

    def forward(self, x, Lu=None, Ld=None):
        squeeze = x.dim() == 2
        if squeeze:
            x = x.unsqueeze(0)

        z_h = self.har(self.norm_h(x))
        z_t = self._topology_branch(x, Lu, Ld)
        if self.use_bimamba:
            z_s = self._scan_branch(x, Lu)
        else:
            z_s = self.sum_mlp(x + z_t)

        gates = torch.softmax(self.gate(torch.cat([z_h, z_s, z_t], dim=-1)), dim=-1)
        z = gates[..., 0:1] * z_h + gates[..., 1:2] * z_s + gates[..., 2:3] * z_t
        z = self.dropout(self.out_proj(z))

        if self.use_residual_ffn:
            out = x + z
            out = out + self.ffn(self.ffn_norm(out))
        else:
            out = self.residual_replacement(torch.cat([x, z], dim=-1))

        return out.squeeze(0) if squeeze else out
