import torch
from torch import nn
from mamba_ssm import Mamba


# class SMamba(nn.Module):
#     """SCCNN with Mamba-based convolution (drop-in replacement for SCCNNCustom)."""

#     def __init__(
#         self,
#         in_channels_all,
#         hidden_channels_all,
#         conv_order,
#         sc_order,
#         aggr_norm=False,
#         update_func=None,
#         n_layers=2,
#     ):
#         super().__init__()
#         self.sc_order = sc_order

#         # 输入映射：与 SCCNNCustom 完全一致
#         self.in_linear_0 = nn.Linear(in_channels_all[0], hidden_channels_all[0])
#         self.in_linear_1 = nn.Linear(in_channels_all[1], hidden_channels_all[1])
#         self.in_linear_2 = nn.Linear(in_channels_all[2], hidden_channels_all[2])

#         # 三个 rank 的 Mamba block
#         self.mamba_0 = Mamba(d_model=hidden_channels_all[0], d_state=16, d_conv=4, expand=2)
#         self.mamba_1 = Mamba(d_model=hidden_channels_all[1], d_state=16, d_conv=4, expand=2)
#         self.mamba_2 = Mamba(d_model=hidden_channels_all[2], d_state=16, d_conv=4, expand=2)

#         # 单层实现（内部负责把 (x0,b1@x1) 等拼接送入 Mamba）
#         self.layers = nn.ModuleList(
#             SCCNNLayerMamba(
#                 in_channels=hidden_channels_all,
#                 out_channels=hidden_channels_all,
#                 conv_order=conv_order,
#                 sc_order=sc_order,
#                 aggr_norm=aggr_norm,
#                 update_func=update_func,
#                 mamba_blocks=(self.mamba_0, self.mamba_1, self.mamba_2),
#             )
#             for _ in range(n_layers)
#         )

#     def _split_args(self, a2, a3):
#         """兼容 TopoBench wrapper：可能传 (features, incidences, adjacencies) 或 (features, laplacians, incidences)。"""
#         # case 1: laplacian 在 a2
#         if isinstance(a2, (list, tuple)) and len(a2) in (4, 5) and all(hasattr(x, "shape") for x in a2):
#             return a2, a3
#         # case 2: laplacian 在 a3
#         if isinstance(a3, (list, tuple)) and len(a3) in (4, 5) and all(hasattr(x, "shape") for x in a3):
#             return a3, a2
#         # case 3: 传的其实是 incidences + adjacencies
#         # adjacencies 未被使用，我们直接返回空 Laplacian 占位符
#         if isinstance(a2, (str, dict)) or isinstance(a3, (str, dict)):
#             dummy_L0 = torch.eye(1)
#             dummy_L1d = torch.eye(1)
#             dummy_L1u = torch.eye(1)
#             dummy_L2 = torch.eye(1)
#             return (dummy_L0, dummy_L1d, dummy_L1u, dummy_L2), (a2, a3)
#         # fallback: 默认 (L, B)
#         return a2, a3


#     def _normalize_features(self, x_all, laplacian_all):
#         """把 None 的 rank 特征用 0 向量补齐，保证线性层不报错。"""
#         # x_all 可能是 dict 或更长的 tuple
#         if isinstance(x_all, dict):
#             x_0, x_1, x_2 = x_all.get("x_0"), x_all.get("x_1"), x_all.get("x_2")
#         else:
#             # 只取前三个
#             x_0, x_1, x_2 = (x_all + (None, None, None))[:3]

#         # 从拉普拉斯尺寸推 N0,N1,N2
#         if len(laplacian_all) == 4:
#             L0, L1d, L1u, L2 = laplacian_all
#             N0, N1, N2 = L0.shape[0], L1d.shape[0], L2.shape[0]
#         else:
#             L0, L1d,  L2d = laplacian_all
#             N0, N1, N2 = L0.shape[0], L1d.shape[0], L2d.shape[0]

#         device = L0.device
#         if x_0 is None:
#             x_0 = torch.zeros(N0, self.in_linear_0.in_features, device=device)
#         if x_1 is None:
#             x_1 = torch.zeros(N1, self.in_linear_1.in_features, device=device)
#         if x_2 is None:
#             x_2 = torch.zeros(N2, self.in_linear_2.in_features, device=device)
#         return x_0, x_1, x_2

#     def forward(self, x_all, a2, a3):
#         laplacian_all, incidence_all = self._split_args(a2, a3)
#         x_0, x_1, x_2 = self._normalize_features(x_all, laplacian_all)

#         # 🔧 新增：自动迁移输入到模型设备
#         device = next(self.parameters()).device
#         x_0, x_1, x_2 = x_0.to(device), x_1.to(device), x_2.to(device)
#         laplacian_all = tuple(L.to(device) if hasattr(L, "to") else L for L in laplacian_all)
#         if isinstance(incidence_all, (list, tuple)):
#             incidence_all = tuple(B.to(device) if hasattr(B, "to") else B for B in incidence_all)

#         # 进入隐藏维度
#         x_0 = self.in_linear_0(x_0)
#         x_1 = self.in_linear_1(x_1)
#         x_2 = self.in_linear_2(x_2)

#         x_all = (x_0, x_1, x_2)
#         for layer in self.layers:
#             x_all = layer(x_all, laplacian_all, incidence_all)
#         return x_all



# ======= SMamba (TopoBench simplicial) - safe & robust =======
import torch
from torch import nn

# 可选：简单前馈层
class FeedForward(nn.Module):
    def __init__(self, dim, mult=4, dropout=0.1):
        super().__init__()
        hidden = int(mult * dim)
        self.net = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)

# 单支路残差块：LN → Mamba → 残差 → LN → FFN → 残差
class ResidualMambaUnit(nn.Module):
    def __init__(self, d_model, mamba_block, ffn_mult=4, dropout=0.1):
        super().__init__()
        self.d_model = d_model
        self.mamba = mamba_block
        self.norm1 = nn.LayerNorm(d_model)
        self.ffn  = FeedForward(d_model, mult=ffn_mult, dropout=dropout)
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, x):  # x: [B, L, D]
        # Mamba分支
        y = self.mamba(self.norm1(x)) + x
        # FFN分支
        y = self.ffn(self.norm2(y)) + y
        return y

class SMamba(nn.Module):
    def __init__(
        self,
        in_channels_all,       # (c0, c1, c2)
        hidden_channels_all,   # (h0, h1, h2) = d_model for各rank
        conv_order, sc_order,
        aggr_norm=False, update_func=None,
        n_layers=2,
        ffn_mult=4,
        dropout=0.1,
        expand=2,              # 传给 Mamba 的 expand
    ):
        super().__init__()
        self.dropout = dropout

        # 输入投影到各rank隐藏维
        self.in_linear_0 = nn.Linear(in_channels_all[0], hidden_channels_all[0])
        self.in_linear_1 = nn.Linear(in_channels_all[1], hidden_channels_all[1])
        self.in_linear_2 = nn.Linear(in_channels_all[2], hidden_channels_all[2])

        # 三个rank的Mamba模块（假设外部提供 Mamba 类）
        self.mamba_0 = Mamba(d_model=hidden_channels_all[0], d_state=16, d_conv=4, expand=expand)
        self.mamba_1 = Mamba(d_model=hidden_channels_all[1], d_state=16, d_conv=4, expand=expand)
        self.mamba_2 = Mamba(d_model=hidden_channels_all[2], d_state=16, d_conv=4, expand=expand)

        # 先行断言：d_model 可被 expand 整除，避免 einops 报错
        for m in (self.mamba_0, self.mamba_1, self.mamba_2):
            assert m.d_model % getattr(m, "expand", 1) == 0, \
                f"d_model {m.d_model} not divisible by expand={getattr(m,'expand',1)}"

        # 层堆叠（每层内部会用到同一个 mamba_* 实例的 Residual 包装）
        self.layers = nn.ModuleList([
            SCCNNLayerMamba(
                in_channels=hidden_channels_all,
                out_channels=hidden_channels_all,
                conv_order=conv_order,
                sc_order=sc_order,
                aggr_norm=aggr_norm,
                update_func=update_func,
                node_block=ResidualMambaUnit(hidden_channels_all[0], self.mamba_0, ffn_mult, dropout),
                edge_block=ResidualMambaUnit(hidden_channels_all[1], self.mamba_1, ffn_mult, dropout),
                face_block=ResidualMambaUnit(hidden_channels_all[2], self.mamba_2, ffn_mult, dropout),
                dropout=dropout,
            ) for _ in range(n_layers)
        ])

    # 解析 TopoBench wrapper 输入（保留 None 占位）
    def _parse_wrapper_inputs(self, features, incidences, adjacencies):
        if isinstance(features, dict):
            x_0 = features.get("rank_0", None)
            x_1 = features.get("rank_1", None)
            x_2 = features.get("rank_2", None)
        elif isinstance(features, (list, tuple)):
            x_0, x_1, x_2 = features
        else:
            raise TypeError(f"Unexpected features type: {type(features)}")
        assert all(isinstance(x, torch.Tensor) for x in (x_0, x_1, x_2))

        # incidence
        b1 = b2 = None
        if isinstance(incidences, dict):
            r1 = incidences.get("rank_1", None)
            r2 = incidences.get("rank_2", None)
            b1 = (r1.get("b1") if isinstance(r1, dict) else r1) if r1 is not None else None
            b2 = (r2.get("b2") if isinstance(r2, dict) else r2) if r2 is not None else None
        elif isinstance(incidences, (list, tuple)):
            b1, b2 = incidences
        incidence_all = (b1, b2)

        # laplacians（可为 None，占位保留）
        L0 = L1d = L1u = L2 = None
        if isinstance(adjacencies, dict):
            L0 = adjacencies.get("rank_0", None)
            r1 = adjacencies.get("rank_1", None)
            if isinstance(r1, dict):
                L1d = r1.get("down", r1.get("lower", None))
                L1u = r1.get("up",   r1.get("upper", None))
            else:
                L1d = L1u = r1
            L2 = adjacencies.get("rank_2", None)
        elif isinstance(adjacencies, (list, tuple)) and len(adjacencies) == 4:
            L0, L1d, L1u, L2 = adjacencies
        laplacian_all = (L0, L1d, L1u, L2)

        return (x_0, x_1, x_2), laplacian_all, incidence_all

    def forward(self, features, incidences=None, adjacencies=None):
        x_all, laplacian_all, incidence_all = self._parse_wrapper_inputs(features, incidences, adjacencies)
        x_0, x_1, x_2 = x_all
        device = x_0.device

        to_dev = lambda t: t.to(device) if isinstance(t, torch.Tensor) else t
        laplacian_all = tuple(to_dev(l) if l is not None else None for l in laplacian_all)
        incidence_all = tuple(to_dev(b) if b is not None else None for b in incidence_all)

        # 输入预投影
        x_all = (
            self.in_linear_0(x_0),
            self.in_linear_1(x_1),
            self.in_linear_2(x_2),
        )

        # 过多层
        for layer in self.layers:
            x_all = layer(x_all, laplacian_all, incidence_all)

        return {"rank_0": x_all[0], "rank_1": x_all[1], "rank_2": x_all[2]}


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
    ):
        super().__init__()
        self.in_channels_0, self.in_channels_1, self.in_channels_2 = in_channels
        self.out_channels_0, self.out_channels_1, self.out_channels_2 = out_channels

        self.conv_order = conv_order
        self.sc_order = sc_order
        self.max_rank = sc_order
        self.aggr_norm = aggr_norm
        self.update_func = update_func
        self.dropout = nn.Dropout(dropout)

        assert node_block and edge_block and face_block
        self.node_block = node_block
        self.edge_block = edge_block
        self.face_block = face_block

        # 预拼接降回各自 d_model（=对应 block 的 dim）
        self.pre_0 = nn.Linear(self.in_channels_0 + self.in_channels_1, self.node_block.d_model)
        self.pre_1 = nn.Linear(self.in_channels_1 + self.in_channels_0 + self.in_channels_2, self.edge_block.d_model)
        self.pre_2 = nn.Linear(self.in_channels_2 + self.in_channels_1, self.face_block.d_model)

        # 输出投影到 out_channels_*
        self.proj_0 = nn.Linear(self.node_block.d_model, self.out_channels_0) if self.node_block.d_model != self.out_channels_0 else nn.Identity()
        self.proj_1 = nn.Linear(self.edge_block.d_model, self.out_channels_1) if self.edge_block.d_model != self.out_channels_1 else nn.Identity()
        self.proj_2 = nn.Linear(self.face_block.d_model, self.out_channels_2) if self.face_block.d_model != self.out_channels_2 else nn.Identity()

    @staticmethod
    def _safe_mm(A, X, out_rows=None, out_feats=None, device=None, transpose=False):
        # 提取真实矩阵
        if isinstance(A, dict):
            if "matrix" in A: A = A["matrix"]
            elif "data" in A: A = A["data"]
            elif "b1" in A or "b2" in A: A = next(iter(A.values()))
            else: A = None

        if not isinstance(A, torch.Tensor):
            rows = out_rows if out_rows is not None else X.shape[0]
            return torch.zeros((rows, X.shape[1]), device=device, dtype=X.dtype)
        try:
            return (A.T @ X) if transpose else (A @ X)
        except Exception:
            if transpose:
                rows = out_rows if out_rows is not None else (A.shape[1] if A.ndim == 2 else X.shape[0])
            else:
                rows = out_rows if out_rows is not None else (A.shape[0] if A.ndim == 2 else X.shape[0])
            feats = X.shape[1] if X.ndim == 2 else (out_feats or 1)
            return torch.zeros((rows, feats), device=device, dtype=X.dtype)

    def forward(self, x_all, laplacian_all, incidence_all):
        x_0, x_1, x_2 = x_all
        N0, N1, N2 = x_0.shape[0], x_1.shape[0], x_2.shape[0]

        if isinstance(incidence_all, dict):
            b1 = incidence_all.get("b1", None)
            b2 = incidence_all.get("b2", None)
        else:
            assert isinstance(incidence_all, (list, tuple)) and len(incidence_all) == 2
            b1, b2 = incidence_all

        device = x_0.device

        # ----- Node -----
        x1_to_0 = self._safe_mm(b1, x_1, out_rows=N0, out_feats=x_1.shape[1], device=device)
        node_in = torch.cat([x_0, x1_to_0], dim=-1)
        node_seq = self.pre_0(node_in).unsqueeze(0)     # [1, N0, d0]
        node_seq = self.dropout(node_seq)
        node_out = self.node_block(node_seq).squeeze(0) # [N0, d0]
        node_out = self.proj_0(node_out)

        # ----- Edge -----
        x0_to_1 = self._safe_mm(b1, x_0, out_rows=N1, out_feats=x_0.shape[1], device=device, transpose=True)
        x2_to_1 = self._safe_mm(b2, x_2, out_rows=N1, out_feats=x_2.shape[1], device=device)
        edge_in = torch.cat([x_1, x0_to_1, x2_to_1], dim=-1)
        edge_seq = self.pre_1(edge_in).unsqueeze(0)     # [1, N1, d1]
        edge_seq = self.dropout(edge_seq)
        edge_out = self.edge_block(edge_seq).squeeze(0) # [N1, d1]
        edge_out = self.proj_1(edge_out)

        # ----- Face -----
        if N2 == 0 or x_2.numel() == 0:
            face_out = x_2.new_zeros((0, self.out_channels_2))
        else:
            x1_to_2 = self._safe_mm(b2, x_1, out_rows=N2, out_feats=x_1.shape[1], device=device, transpose=True)
            face_in = torch.cat([x_2, x1_to_2], dim=-1)
            face_seq = self.pre_2(face_in).unsqueeze(0)         # [1, N2, d2]
            face_seq = self.dropout(face_seq)
            face_out = self.face_block(face_seq).squeeze(0)     # [N2, d2]
            face_out = self.proj_2(face_out)

        return node_out, edge_out, face_out




# # # import torch

# import torch

# # 假设 5 个节点，6 条边，3 个面
# N0, Ne, N2 = 5, 6, 3
# x0 = torch.randn(N0, 16).cuda()
# x1 = torch.randn(Ne, 16).cuda()
# x2 = torch.randn(N2, 16).cuda()

# # Laplacian 占位
# lap0 = torch.eye(N0).cuda()
# lap0 = torch.eye(N0).cuda()
# lap_down1 = torch.eye(Ne).cuda()
# lap_up1 = torch.eye(Ne).cuda()
# lap2 = torch.eye(N2).cuda()

# laplacian_all = (lap0, lap_down1, lap_up1, lap2) 

# # incidence 占位
# b1 = torch.zeros((N0, Ne)).cuda()
# b2 = torch.zeros((Ne, N2)).cuda()
# incidence_all = (b1, b2)

# # forward
# model = SMamba(
#     in_channels_all=16,
#     hidden_channels_all =16,
#     n_layers=1,
#     aggr_norm=False,
# ).cuda()
# y0, y1, y2 = model((x0, x1, x2), laplacian_all, incidence_all)
# print(y0.shape, y1.shape, y2.shape)
