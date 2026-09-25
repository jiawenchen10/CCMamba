"""
Mamba-based Convolutional Cell Convolutional Network (CCCN-Mamba)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from mamba_ssm import Mamba


# ──────────────────────────────────────────────
# 排序工具
# ──────────────────────────────────────────────
from collections import deque

def bfs_ordering_from_laplacian(L_matrix, device, threshold=1e-6):
    """
    优化版：
    - 稀疏矩阵直接读 indices，避免 to_dense 的 O(N²) 内存
    - 稠密矩阵用 torch.nonzero 向量化提取边，避免双重 Python 循环
    - BFS 队列换用 deque，pop 从 O(N) 降到 O(1)
    """
    # ── 1. 提取对角（用于排序优先级）──────────────────
    if L_matrix.is_sparse:
        L_coo   = L_matrix.coalesce()
        indices = L_coo.indices()   # [2, nnz]
        values  = L_coo.values()    # [nnz]

        # 对角元素：row == col
        diag_mask = (indices[0] == indices[1])
        N = L_matrix.size(0)
        diag = torch.zeros(N, device=device)
        if diag_mask.any():
            diag[indices[0][diag_mask]] = values[diag_mask].to(device)

        # 非对角非零元 → 邻接表
        off_mask = (~diag_mask) & (values.abs() > threshold)
        rows = indices[0][off_mask].tolist()
        cols = indices[1][off_mask].tolist()

    else:
        N    = L_matrix.size(0)
        diag = L_matrix.diagonal().to(device)

        # 向量化找非对角非零元，避免双重循环
        mask = (L_matrix.abs() > threshold)
        mask.fill_diagonal_(False)
        rc   = mask.nonzero(as_tuple=False)   # [nnz, 2]
        rows = rc[:, 0].tolist()
        cols = rc[:, 1].tolist()

    # ── 2. 构建邻接表 ─────────────────────────────────
    adj = [[] for _ in range(N)]
    for r, c in zip(rows, cols):
        adj[r].append(c)

    # ── 3. BFS（deque 保证 popleft O(1)）─────────────
    diag_list = diag.cpu().tolist()
    visited   = [False] * N
    order     = []

    def bfs_from(start):
        q = deque([start])
        visited[start] = True
        while q:
            node = q.popleft()                          # O(1)
            order.append(node)
            neighbors = sorted(
                [nb for nb in adj[node] if not visited[nb]],
                key=lambda v: diag_list[v], reverse=True
            )
            for nb in neighbors:
                visited[nb] = True
                q.append(nb)

    bfs_from(max(range(N), key=lambda v: diag_list[v]))

    while len(order) < N:
        unvisited = [v for v in range(N) if not visited[v]]
        if not unvisited:
            break
        bfs_from(max(unvisited, key=lambda v: diag_list[v]))

    return torch.tensor(order, dtype=torch.long, device=device)


def get_ordering_perm(x, strategy="canonical", L_matrix=None):
    """
    Args:
        x:          cell特征 [L, F] 或 [1, L, F]
        strategy:   canonical | norm_desc | norm_asc | reverse |
                    random | degree | bfs
        L_matrix:   Hodge Laplacian，strategy为 degree/bfs 时需要
    Returns:
        perm, perm_inv : 排列索引与逆排列索引，均为 [L]
    """
    x_2d   = x.squeeze(0) if x.dim() == 3 else x
    L      = x_2d.size(0)
    device = x_2d.device

    if strategy == "canonical":
        perm = torch.arange(L, device=device)

    elif strategy == "norm_desc":
        perm = x_2d.detach().norm(dim=-1).argsort(descending=True)

    elif strategy == "norm_asc":
        perm = x_2d.detach().norm(dim=-1).argsort(descending=False)

    elif strategy == "reverse":                                                                   
        perm = torch.arange(L - 1, -1, -1, device=device)

    elif strategy == "random":
        perm = torch.randperm(L, device=device)

    elif strategy == "degree":
        if L_matrix is None:
            perm = torch.arange(L, device=device)
        else:
            diag = (L_matrix.to_dense() if L_matrix.is_sparse
                    else L_matrix).diagonal()
            perm = diag.argsort(descending=True)

    elif strategy == "bfs":
        if L_matrix is None:
            perm = torch.arange(L, device=device)
        else:
            perm = bfs_ordering_from_laplacian(L_matrix, device)

    else:
        raise ValueError(f"Unknown strategy: '{strategy}'")

    return perm, perm.argsort()


# ──────────────────────────────────────────────
# 模型
# ──────────────────────────────────────────────

class CCMamba(nn.Module):
    def __init__(
        self,
        in_channels,
        n_layers=4,
        dropout=0.1,
        d_state=16,       # ← Hydra config 里的参数，透传给 Mamba
        d_conv=4,         # ← 同上
        expand=2,         # ← 同上
        ordering="bfs",
    ):
        super().__init__()
        self.layers = nn.ModuleList([
            CCMambaLayer(
                in_channels,
                d_state=d_state,
                d_conv=d_conv,
                expand=expand,
                dropout=dropout,
                ordering=ordering,
            )
            for _ in range(n_layers)
        ])
        self.norm_out = nn.LayerNorm(in_channels)
        self.dropout  = nn.Dropout(dropout)

    def forward(self, x, Ld=None, Lu=None):
        for layer in self.layers:
            x = layer(x, Lu, Ld)
        return self.norm_out(x)


class CCMambaLayer(nn.Module):
    def __init__(self, F, d_state=16, d_conv=4, expand=2,
                 dropout=0.1,  ordering="canonical"):             # ← 新增
        super().__init__()
        self.ordering = ordering                             # ← 保存

        self.norm_h = nn.LayerNorm(F)
        self.norm_s = nn.LayerNorm(F)
        self.norm_i = nn.LayerNorm(F)

        self.har = nn.Sequential(
            nn.Linear(F, F * 2),
            nn.GELU(),
            nn.Linear(F * 2, F)
        )
        self.sol_mamba = Mamba(d_model=F, d_state=d_state, d_conv= d_conv, expand=expand)
        self.irr_mamba = Mamba(d_model=F, d_state=d_state, d_conv= d_conv, expand=expand)

        self.gate     = nn.Linear(F * 3, 3)
        self.out_proj = nn.Linear(F, F)
        self.dropout  = nn.Dropout(0.1)

    def _mamba_with_order(self, x, mamba_block, L_matrix):
        """排序 → Mamba → 还原，canonical时直接跳过。"""
        if self.ordering == "canonical":
            return mamba_block(x)
        perm, perm_inv = get_ordering_perm(x, self.ordering, L_matrix)
        out = mamba_block(x[:, perm, :])      # [1, L, F]
        return out[:, perm_inv, :]            # 还原顺序

    def forward(self, x, Lu=None, Ld=None):
        squeeze = x.dim() == 2
        if squeeze:
            x = x.unsqueeze(0)

        z_h = self.har(self.norm_h(x))
        # sol 用 Lu 排序，irr 用 Ld 排序
        z_s = self._mamba_with_order(self.norm_s(x), self.sol_mamba, Lu)
        z_i = self._mamba_with_order(self.norm_i(x), self.irr_mamba, Ld)

        gates = torch.softmax(
            self.gate(torch.cat([z_h, z_s, z_i], dim=-1)), dim=-1
        )
        z = (gates[..., 0:1] * z_h +
             gates[..., 1:2] * z_s +
             gates[..., 2:3] * z_i)

        out = x + self.dropout(self.out_proj(z))

        if squeeze:
            out = out.squeeze(0)
        return out
