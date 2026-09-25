import torch
from torch import nn
from collections import deque
from mamba_ssm import Mamba


# ──────────────────────────────────────────────
# 排序工具
# ──────────────────────────────────────────────

def bfs_ordering_from_laplacian(L_matrix, device, threshold=1e-6):
    if L_matrix.is_sparse:
        L_coo   = L_matrix.coalesce()
        indices = L_coo.indices()
        values  = L_coo.values()
        N       = L_matrix.size(0)
        diag    = torch.zeros(N, device=device)
        d_mask  = (indices[0] == indices[1])
        if d_mask.any():
            diag[indices[0][d_mask]] = values[d_mask].to(device)
        off_mask = (~d_mask) & (values.abs() > threshold)
        rows = indices[0][off_mask].tolist()
        cols = indices[1][off_mask].tolist()
    else:
        N    = L_matrix.size(0)
        diag = L_matrix.diagonal().to(device)
        mask = (L_matrix.abs() > threshold)
        mask.fill_diagonal_(False)
        rc   = mask.nonzero(as_tuple=False)
        rows = rc[:, 0].tolist()
        cols = rc[:, 1].tolist()

    adj = [[] for _ in range(N)]
    for r, c in zip(rows, cols):
        adj[r].append(c)

    diag_list = diag.cpu().tolist()
    visited, order = [False] * N, []

    def bfs_from(start):
        q = deque([start])
        visited[start] = True
        while q:
            node = q.popleft()
            order.append(node)
            for nb in sorted([nb for nb in adj[node] if not visited[nb]],
                             key=lambda v: diag_list[v], reverse=True):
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
    消融排序策略入口。

    strategy 可选值
    ---------------
    canonical  : 原始顺序（不排序，基线）
    norm_desc  : 特征 L2 范数降序
    norm_asc   : 特征 L2 范数升序
    reverse    : 直接翻转
    random     : 随机打乱（训练期数据增强）
    degree     : Laplacian 对角元素降序（需 L_matrix）
    bfs        : 从 Laplacian 导出 BFS 顺序（需 L_matrix）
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
        raise ValueError(
            f"Unknown strategy '{strategy}'. "
            f"Choose from: canonical, norm_desc, norm_asc, "
            f"reverse, random, degree, bfs."
        )

    return perm, perm.argsort()


# ──────────────────────────────────────────────
# 基础模块（不变）
# ──────────────────────────────────────────────

class FeedForward(nn.Module):
    def __init__(self, dim, mult=4, dropout=0.1):
        super().__init__()
        hidden = int(mult * dim)
        self.net = nn.Sequential(
            nn.Linear(dim, hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden, dim), nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


class DropPath(nn.Module):
    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        self.drop_prob = float(drop_prob)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep_prob = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
        random_tensor.floor_()
        return x / keep_prob * random_tensor


class ResidualMambaUnit(nn.Module):
    def __init__(self, d_model, mamba_block, ffn_mult=4, dropout=0.1, drop_path=0.0):
        super().__init__()
        self.d_model    = d_model
        self.mamba      = mamba_block
        self.norm1      = nn.LayerNorm(d_model)
        self.norm2      = nn.LayerNorm(d_model)
        self.ffn        = FeedForward(d_model, mult=ffn_mult, dropout=dropout)
        self.dropout    = nn.Dropout(dropout)
        self.drop_path1 = DropPath(drop_path) if drop_path > 0 else nn.Identity()
        self.drop_path2 = DropPath(drop_path) if drop_path > 0 else nn.Identity()

    def forward(self, x):   # x: [B, L, D]
        h = self.dropout(self.mamba(self.norm1(x)))
        x = x + self.drop_path1(h)
        h = self.dropout(self.ffn(self.norm2(x)))
        x = x + self.drop_path2(h)
        return x


# ──────────────────────────────────────────────
# SCCNNLayerMamba（新增 ordering 与 _run_block）
# ──────────────────────────────────────────────

class SCCNNLayerMamba(nn.Module):
    def __init__(
        self,
        in_channels, out_channels,
        conv_order, sc_order,
        aggr_norm=False, update_func=None,
        node_block: ResidualMambaUnit = None,
        edge_block: ResidualMambaUnit = None,
        face_block: ResidualMambaUnit = None,
        dropout=0.1,
        ordering="random",    # ← 消融实验入口
    ):
        super().__init__()
        self.in_channels_0,  self.in_channels_1,  self.in_channels_2  = in_channels
        self.out_channels_0, self.out_channels_1, self.out_channels_2 = out_channels
        self.conv_order  = conv_order
        self.sc_order    = sc_order
        self.max_rank    = sc_order
        self.aggr_norm   = aggr_norm
        self.update_func = update_func
        self.dropout     = nn.Dropout(dropout)
        self.ordering    = ordering          # ← 保存策略名

        assert node_block and edge_block and face_block
        self.node_block = node_block
        self.edge_block = edge_block
        self.face_block = face_block

        self.ln_0 = nn.LayerNorm(self.in_channels_0)
        self.ln_1 = nn.LayerNorm(self.in_channels_1)
        self.ln_2 = nn.LayerNorm(self.in_channels_2)

        self.pre_0 = nn.Linear(self.in_channels_0 + self.in_channels_1,
                               self.node_block.d_model)
        self.pre_1 = nn.Linear(self.in_channels_1 + self.in_channels_0 + self.in_channels_2,
                               self.edge_block.d_model)
        self.pre_2 = nn.Linear(self.in_channels_2 + self.in_channels_1,
                               self.face_block.d_model)

        self.proj_0 = (nn.Linear(self.node_block.d_model, self.out_channels_0)
                       if self.node_block.d_model != self.out_channels_0 else nn.Identity())
        self.proj_1 = (nn.Linear(self.edge_block.d_model, self.out_channels_1)
                       if self.edge_block.d_model != self.out_channels_1 else nn.Identity())
        self.proj_2 = (nn.Linear(self.face_block.d_model, self.out_channels_2)
                       if self.face_block.d_model != self.out_channels_2 else nn.Identity())

    @staticmethod
    def _safe_mm(A, X, out_rows=None, out_feats=None):
        if isinstance(A, dict):
            if   "matrix" in A: A = A["matrix"]
            elif "data"   in A: A = A["data"]
            elif "b1" in A or "b2" in A: A = next(iter(A.values()))
            else: A = None
        if not isinstance(A, torch.Tensor):
            rows  = out_rows  if out_rows  is not None else X.shape[0]
            feats = X.shape[1] if X.ndim == 2 else (out_feats or 1)
            return X.new_zeros((rows, feats))
        if A.is_sparse or A.is_sparse_csr:
            return torch.sparse.mm(A, X)
        return A @ X

    def _run_block(self, feat_2d, block, L_matrix):
        """
        消融排序核心：
          feat_2d [N, D]  →  排序  →  unsqueeze  →  block  →  squeeze  →  还原
        canonical 时跳过排序，零额外开销。

        Laplacian 对应关系（消融时各 rank 用各自的拓扑信息）：
          node_block ← L0
          edge_block ← L1d（下 Laplacian）
          face_block ← L2
        """
        if self.ordering == "canonical":
            seq = self.dropout(feat_2d.unsqueeze(0))    # [1, N, D]
            return block(seq).squeeze(0)                # [N, D]

        perm, perm_inv = get_ordering_perm(
            feat_2d, strategy=self.ordering, L_matrix=L_matrix
        )
        seq = self.dropout(feat_2d[perm].unsqueeze(0))  # [1, N, D]
        out = block(seq).squeeze(0)                     # [N, D]
        return out[perm_inv]                            # 还原顺序 [N, D]

    def forward(self, x_all, laplacian_all, incidence_all):
        x_0, x_1, x_2 = x_all
        N0, N1, N2 = x_0.shape[0], x_1.shape[0], x_2.shape[0]

        if isinstance(incidence_all, dict):
            b1 = incidence_all.get("b1", None)
            b2 = incidence_all.get("b2", None)
        else:
            b1, b2 = incidence_all

        # 各 rank 对应的 Laplacian（消融排序时使用）
        L0, L1d, L1u, L2 = laplacian_all

        x0_ln = self.ln_0(x_0)
        x1_ln = self.ln_1(x_1)
        x2_ln = self.ln_2(x_2)

        # ----- Node（排序依据 L0）-----
        x1_to_0 = self._safe_mm(b1, x1_ln, out_rows=N0, out_feats=x_1.shape[1])
        node_in  = self.pre_0(torch.cat([x0_ln, x1_to_0], dim=-1))
        node_out = self.proj_0(self._run_block(node_in, self.node_block, L0))

        # ----- Edge（排序依据 L1d）-----
        x0_to_1 = self._safe_mm(
            b1.transpose(0, 1) if isinstance(b1, torch.Tensor) else b1,
            x0_ln, out_rows=N1, out_feats=x_0.shape[1])
        x2_to_1 = self._safe_mm(b2, x2_ln, out_rows=N1, out_feats=x_2.shape[1])
        edge_in  = self.pre_1(torch.cat([x1_ln, x0_to_1, x2_to_1], dim=-1))
        edge_out = self.proj_1(self._run_block(edge_in, self.edge_block, L1d))

        # ----- Face（排序依据 L2）-----
        if N2 == 0 or x_2.numel() == 0:
            face_out = x_2.new_zeros((0, self.out_channels_2))
        else:
            x1_to_2 = self._safe_mm(
                b2.transpose(0, 1) if isinstance(b2, torch.Tensor) else b2,
                x1_ln, out_rows=N2, out_feats=x_1.shape[1])
            face_in  = self.pre_2(torch.cat([x2_ln, x1_to_2], dim=-1))
            face_out = self.proj_2(self._run_block(face_in, self.face_block, L2))

        return node_out, edge_out, face_out


# ──────────────────────────────────────────────
# SMamba 主网络（新增 ordering 参数）
# ──────────────────────────────────────────────

class SMamba(nn.Module):
    def __init__(
        self,
        in_channels_all,
        hidden_channels_all,
        conv_order, sc_order,
        aggr_norm=False, update_func=None,
        n_layers=2,
        ffn_mult=4,
        dropout=0.1,
        expand=2,
        d_state=16,
        max_drop_path=0.1,
        ordering="canonical",    # ← 消融实验入口，透传到每层
    ):
        super().__init__()
        self.dropout     = dropout
        self.conv_order  = conv_order
        self.sc_order    = sc_order
        self.aggr_norm   = aggr_norm
        self.update_func = update_func
        self.ordering    = ordering

        self.in_linear_0 = nn.Linear(in_channels_all[0], hidden_channels_all[0])
        self.in_linear_1 = nn.Linear(in_channels_all[1], hidden_channels_all[1])
        self.in_linear_2 = nn.Linear(in_channels_all[2], hidden_channels_all[2])

        d0, d1, d2 = hidden_channels_all
        self.hidden_channels_all = hidden_channels_all
        self.expand        = expand
        self.n_layers      = n_layers
        self.max_drop_path = max_drop_path

        drop_paths = self._get_drop_path_list(n_layers, max_drop_path)

        self.layers = nn.ModuleList()
        for layer_idx in range(n_layers):
            mamba_0 = Mamba(d_model=d0, d_state=d_state, d_conv=4, expand=expand)
            mamba_1 = Mamba(d_model=d1, d_state=d_state, d_conv=4, expand=expand)
            mamba_2 = Mamba(d_model=d2, d_state=d_state, d_conv=4, expand=expand)
            for m in (mamba_0, mamba_1, mamba_2):
                assert m.d_model % getattr(m, "expand", expand) == 0

            dp = drop_paths[layer_idx]
            self.layers.append(SCCNNLayerMamba(
                in_channels=hidden_channels_all,
                out_channels=hidden_channels_all,
                conv_order=conv_order,
                sc_order=sc_order,
                aggr_norm=aggr_norm,
                update_func=update_func,
                node_block=ResidualMambaUnit(d0, mamba_0, ffn_mult, dropout, dp),
                edge_block=ResidualMambaUnit(d1, mamba_1, ffn_mult, dropout, dp),
                face_block=ResidualMambaUnit(d2, mamba_2, ffn_mult, dropout, dp),
                dropout=dropout,
                ordering=ordering,          # ← 透传
            ))

    @staticmethod
    def _get_drop_path_list(n_layers, max_drop=0.1):
        if n_layers <= 1 or max_drop <= 0:
            return [0.0] * n_layers
        return [max_drop * i / (n_layers - 1) for i in range(n_layers)]

    def _parse_wrapper_inputs(self, features, incidences, adjacencies):
        if isinstance(features, dict):
            x_0 = features.get("rank_0", None)
            x_1 = features.get("rank_1", None)
            x_2 = features.get("rank_2", None)
        elif isinstance(features, (list, tuple)):
            x_0, x_1, x_2 = features
        else:
            # 兼容 DomainDataBatch
            try:
                x_0 = getattr(features, "x_0", getattr(features, "rank_0", None))
                x_1 = getattr(features, "x_1", getattr(features, "rank_1", None))
                x_2 = getattr(features, "x_2", getattr(features, "rank_2", None))
                if x_0 is None or x_1 is None or x_2 is None:
                    raise AttributeError(
                        f"Available: {[a for a in dir(features) if not a.startswith('_')]}"
                    )
            except AttributeError as e:
                raise TypeError(f"Cannot extract rank features from {type(features)}: {e}")

        assert all(isinstance(x, torch.Tensor) for x in (x_0, x_1, x_2))

        b1 = b2 = None
        if isinstance(incidences, dict):
            r1 = incidences.get("rank_1", None)
            r2 = incidences.get("rank_2", None)
            b1 = (r1.get("b1") if isinstance(r1, dict) else r1) if r1 is not None else None
            b2 = (r2.get("b2") if isinstance(r2, dict) else r2) if r2 is not None else None
        elif isinstance(incidences, (list, tuple)):
            b1, b2 = incidences
        incidence_all = (b1, b2)

        L0 = L1d = L1u = L2 = None
        if isinstance(adjacencies, dict):
            L0  = adjacencies.get("rank_0", None)
            r1  = adjacencies.get("rank_1", None)
            if isinstance(r1, dict):
                L1d = r1.get("down", r1.get("lower", None))
                L1u = r1.get("up",   r1.get("upper", None))
            else:
                L1d = L1u = r1
            L2  = adjacencies.get("rank_2", None)
        elif isinstance(adjacencies, (list, tuple)) and len(adjacencies) == 4:
            L0, L1d, L1u, L2 = adjacencies
        laplacian_all = (L0, L1d, L1u, L2)

        return (x_0, x_1, x_2), laplacian_all, incidence_all

    def forward(self, features, incidences=None, adjacencies=None):
        x_all, laplacian_all, incidence_all = self._parse_wrapper_inputs(
            features, incidences, adjacencies
        )
        x_0, x_1, x_2 = x_all
        device = x_0.device

        def to_dev(t):
            return t.to(device) if isinstance(t, torch.Tensor) else t

        laplacian_all = tuple(to_dev(l) if l is not None else None for l in laplacian_all)
        incidence_all = tuple(to_dev(b) if b is not None else None for b in incidence_all)

        x_all = (
            self.in_linear_0(x_0),
            self.in_linear_1(x_1),
            self.in_linear_2(x_2),
        )

        for layer in self.layers:
            x_all = layer(x_all, laplacian_all, incidence_all)

        return {"rank_0": x_all[0], "rank_1": x_all[1], "rank_2": x_all[2]}
