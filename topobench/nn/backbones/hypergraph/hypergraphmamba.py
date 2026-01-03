import torch
import torch.nn as nn
from mamba_ssm import Mamba
from typing import Optional, Union, List

# -------------------------
# 单层 Hypergraph Mamba
# -------------------------

# class HypergraphMambaLayer(nn.Module):
#     def __init__(self, in_channels: int, out_channels: int, heads: int = 1,
#                  d_state: int = 16, expand: int = 2, dropout: float = 0.0):
#         super().__init__()
#         self.heads = heads
#         self.out_channels = out_channels
#         self.dropout = nn.Dropout(dropout)

#         # 每个 head 的序列处理
#         self.heads_proj = nn.ModuleList([
#             nn.Sequential(
#                 nn.Linear(in_channels, out_channels),  # 将输入映射到 Mamba 的 d_model
#                 nn.ReLU(),
#                 Mamba(d_model=out_channels, d_state=d_state, expand=expand),
#                 nn.Linear(out_channels, out_channels)  # 输出层
#             ) for _ in range(heads)
#         ])

#     def forward(self, x, edge_index, edge_attr=None, edge_weight=None, num_nodes=None, num_edges=None):
#         device = x.device
        
#         # ✅ 修复：如果 edge_index 是稀疏张量，转换为密集张量
#         if edge_index.is_sparse:
#             edge_index = edge_index.to_dense()
        
#         # 正确：取第一行作为节点索引，第二行作为超边索引
#         node_idx = edge_index[0]  # shape: [num_connections]
#         hyper_idx = edge_index[1] # shape: [num_connections]

#         if isinstance(node_idx, int):
#             node_idx = torch.tensor([node_idx], device=device)
#         if isinstance(hyper_idx, int):
#             hyper_idx = torch.tensor([hyper_idx], device=device)
#         node_idx = node_idx.view(-1)
#         hyper_idx = hyper_idx.view(-1)

#         if num_nodes is None:
#             # ✅ 修复：确保 max().item() 是整数
#             num_nodes = int(node_idx.max().item()) + 1
#         if num_edges is None:
#             # ✅ 修复：确保 max().item() 是整数
#             num_edges = int(hyper_idx.max().item()) + 1

#         # 构建 incidence lists
#         edge_to_nodes = [[] for _ in range(num_edges)]
#         node_to_edges = [[] for _ in range(num_nodes)]
#         for idx in range(len(node_idx)):
#             # ✅ 修复：确保 n 和 e 是 Python 整数
#             n = int(node_idx[idx].item())
#             e = int(hyper_idx[idx].item())
#             edge_to_nodes[e].append(idx)
#             node_to_edges[n].append(idx)

#         edge_emb_heads = []
#         for head_id, head in enumerate(self.heads_proj):
#             edge_emb = torch.zeros((num_edges, self.out_channels), device=device)
#             for e, edges in enumerate(edge_to_nodes):
#                 if len(edges) > 0:
#                     # ✅ 修复：确保 nodes 是 Python 整数列表
#                     nodes = [int(node_idx[i].item()) for i in edges]
#                     seq = x[nodes]  # [L, D_in]

#                     # ✅ 修复：确保 seq 是 2D
#                     if seq.dim() == 0:  # 标量 -> [1, 1] -> [1, D_in] (不合理，抛出错误)
#                         raise ValueError(f"Encountered 0D seq. x.shape: {x.shape}, nodes: {nodes}")
#                     elif seq.dim() == 1:  # [D] -> [1, D]
#                         seq = seq.unsqueeze(0)

#                     # 通过 head 处理
#                     seq_mapped = head[0](seq)  # [L, D_out]
#                     seq_mapped = head[1](seq_mapped)  # ReLU

#                     # Mamba expects [B, L, D] where B is batch size
#                     if seq_mapped.dim() == 2:  # [L, D] -> [1, L, D]
#                         seq_mapped = seq_mapped.unsqueeze(0)  # [1, L, D]

#                     # Pass through Mamba
#                     seq_out = head[2](seq_mapped)  # [B, L, D]
#                     seq_out = seq_out.squeeze(0)  # [L, D]

#                     # Pass through final Linear
#                     seq_out = head[3](seq_out)  # [L, D]

#                     if edge_weight is not None:
#                         weights = edge_weight[edges].unsqueeze(-1)
#                         seq_out = seq_out * weights
#                         edge_emb[int(e)] = seq_out.sum(dim=0) / (weights.sum() + 1e-6)
#                     else:
#                         edge_emb[int(e)] = seq_out.mean(dim=0)
#             edge_emb_heads.append(edge_emb)

#         node_emb_heads = []
#         for edge_emb in edge_emb_heads:
#             node_emb = torch.zeros((num_nodes, self.out_channels), device=device)
#             for n, edges in enumerate(node_to_edges):
#                 if len(edges) > 0:
#                     # ✅ 修复：确保 hyperedges 是 Python 整数列表
#                     hyperedges = [int(hyper_idx[i].item()) for i in edges]
#                     seq = edge_emb[hyperedges]  # [num_hyperedges, D]

#                     # ✅ 修复：确保 seq 是 2D
#                     if seq.dim() == 0:  # 标量 -> [1, 1] -> [1, D] (不合理，抛出错误)
#                         raise ValueError(f"Encountered 0D seq in node_emb. edge_emb.shape: {edge_emb.shape}, hyperedges: {hyperedges}")
#                     elif seq.dim() == 1:  # [D] -> [1, D]
#                         seq = seq.unsqueeze(0)

#                     if edge_weight is not None:
#                         weights = edge_weight[edges].unsqueeze(-1)
#                         seq = seq * weights
#                         node_emb[n] = seq.sum(dim=0) / (weights.sum() + 1e-6)
#                     else:
#                         node_emb[n] = seq.mean(dim=0)
#             node_emb_heads.append(node_emb)

#         out = torch.cat(node_emb_heads, dim=-1)
#         out = self.dropout(out)
#         return out




import torch
import torch.nn as nn
from typing import Union, List
from mamba_ssm import Mamba

# -------------------------
# 单层 Hypergraph Mamba
# -------------------------
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_scatter import scatter_mean, scatter_softmax
from mamba_ssm import Mamba


class HypergraphMambaLayer(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, heads: int = 1,
                 d_state: int = 16, expand: int = 2, dropout: float = 0.1):
        super().__init__()
        self.heads = heads
        self.out_channels = out_channels

        # ---------- 基础层 ----------
        self.linear_in  = nn.Linear(in_channels, out_channels)
        self.mamba_fwd  = Mamba(d_model=out_channels, d_state=d_state, expand=expand)
        self.mamba_bwd  = Mamba(d_model=out_channels, d_state=d_state, expand=expand)
        self.linear_out = nn.Linear(out_channels, out_channels)

        # 双向融合权重（用 sigmoid 约束到 0~1）
        self.alpha = nn.Parameter(torch.tensor(0.5))

        # ---------- 归一化 / FFN / Dropout / 残差 ----------
        self.norm_in  = nn.LayerNorm(in_channels)     # 给输入 x 用（形状 [N, in_channels]）
        self.norm_mid = nn.LayerNorm(out_channels)    # 给投影/聚合后的特征用（[*, out_channels]）

        self.ffn = nn.Sequential(
            nn.Linear(out_channels, out_channels * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(out_channels * 2, out_channels),
            nn.Dropout(dropout),
        )
        self.dropout  = nn.Dropout(dropout)
        self.residual = True

        # einops 内部分块常要求 d_model 能被 expand 整除
        assert out_channels % expand == 0, f"out_channels({out_channels}) must be divisible by expand({expand})"

    @staticmethod
    def _to_edge_index(edge_index: torch.Tensor) -> torch.Tensor:
        if not isinstance(edge_index, torch.Tensor):
            edge_index = edge_index.coalesce().indices()
        elif edge_index.is_sparse:
            edge_index = edge_index.to_dense()
        return edge_index.long()

    def forward(
        self, 
        x, 
        edge_index, 
        edge_attr=None, 
        edge_weight=None, 
        num_nodes=None, 
        num_edges=None
    ):
        # ---------- 稀疏兼容处理 ----------
        edge_index = self._to_edge_index(edge_index)
        node_idx   = edge_index[0]
        hyper_idx  = edge_index[1]

        N = num_nodes if num_nodes is not None else (int(node_idx.max()) + 1 if node_idx.numel() > 0 else x.size(0))
        E = num_edges if num_edges is not None else (int(hyper_idx.max()) + 1 if hyper_idx.numel() > 0 else 0)

        # ---------- 节点 -> 超边 ----------
        x_in = self.norm_in(x)                 # [N, Fin]
        node_feat = self.linear_in(x_in)       # [N, D]
        node_feat = self.norm_mid(node_feat)   # 先投影再 LN 更稳

        if E == 0:
            # 没有超边：直接在节点侧做一次 FFN 残差并返回
            out = self.norm_mid(node_feat)
            out = out + self.ffn(out) if self.residual else self.ffn(out)
            return self.dropout(out)

        hyper_emb = scatter_mean(node_feat[node_idx], hyper_idx, dim=0, dim_size=E)  # [E, D]
        hyper_emb = self.norm_mid(hyper_emb)

        # ---------- 双向 Mamba（序列维是超边集合 E） ----------
        seq = hyper_emb.unsqueeze(0)                         # [1, E, D]
        h_fwd = self.mamba_fwd(seq)                          # [1, E, D]
        h_bwd = self.mamba_bwd(torch.flip(seq, [1]))         # [1, E, D] 反向
        h_bwd = torch.flip(h_bwd, [1])                       # 翻回正序

        a = torch.sigmoid(self.alpha)
        h = a * h_fwd.squeeze(0) + (1 - a) * h_bwd.squeeze(0)  # [E, D]

        # ---------- 输出映射 ----------
        h = self.linear_out(h)                               # [E, D]

        # ---------- 超边 -> 节点 ----------
        node_emb = scatter_mean(h[hyper_idx], node_idx, dim=0, dim_size=N)  # [N, D]
        node_emb = self.norm_mid(node_emb)

        # ---------- 残差 + FFN ----------
        out = node_emb + self.ffn(node_emb) if self.residual else self.ffn(node_emb)
        return self.dropout(out)




# -------------------------
# 多层 Hypergraph Mamba
# -------------------------
class Hypergraphmamba(nn.Module):
    def __init__(self,
                 in_channels: int,
                 out_channels: int,
                 hidden_dim: int = 128,
                 num_heads: Union[int, List[int]] = 4,
                 n_layers: int = 2,
                 d_state: int = 16,
                 expand: int = 2,
                 dropout: float = 0.1,
                 norm: str = "layer",
                 residual: bool = True,
                 use_edge_norm: bool = False):
        super().__init__()
        self.n_layers = n_layers
        self.residual = residual
        self.hidden_dim = hidden_dim
        self.use_edge_norm = use_edge_norm

        # ✅ 统一 heads 参数
        if isinstance(num_heads, int):
            self.heads = [num_heads] * n_layers
        elif isinstance(num_heads, (list, tuple)) and len(num_heads) == n_layers:
            self.heads = list(num_heads)
        else:
            raise ValueError(f"num_heads must be int or list of length {n_layers}, got {num_heads}")

        # ---------- 构建每层 ----------
        self.hgat_layers = nn.ModuleList()
        for l in range(n_layers):
            in_c = in_channels if l == 0 else  hidden_dim
            self.hgat_layers.append(
                HypergraphMambaLayer(in_c, hidden_dim, heads=self.heads[l],
                                     d_state=d_state, expand=expand, dropout=dropout)
            )

        # ---------- 归一化 ----------
        # self.norms = nn.ModuleList()
        # for l in range(n_layers):
        #     dim = self.heads[l] * hidden_dim
        #     if norm == "layer":
        #         self.norms.append(nn.LayerNorm(dim))
        #     elif norm == "batch":
        #         self.norms.append(nn.BatchNorm1d(dim))
        #     else:
        #         self.norms.append(nn.Identity())

        # ---------- 归一化 ----------
        self.norms = nn.ModuleList()
        for l in range(n_layers):
            dim = hidden_dim  # ✅ 修正这里
            if norm == "layer":
                self.norms.append(nn.LayerNorm(dim))
            elif norm == "batch":
                self.norms.append(nn.BatchNorm1d(dim))
            else:
                self.norms.append(nn.Identity())

        # ---------- 输出层 ----------
        self.out_proj = nn.Linear(hidden_dim, out_channels)

    def forward(self, x, edge_index, edge_attr=None, edge_weight=None):
        out = x

        for i, layer in enumerate(self.hgat_layers):
            prev = out
            out = layer(out, edge_index, edge_attr=edge_attr, edge_weight=edge_weight)
            if self.residual and out.shape == prev.shape:
                out = out + prev
            out = self.norms[i](out)

        out = self.out_proj(out)

        return out   
 


# import torch
# import torch.nn as nn
# import torch.nn.functional as F
# from typing import Union, List, Optional
# from torch_scatter import scatter_mean
# from mamba_ssm import Mamba


# # -------------------------
# # 基础组件：FFN
# # -------------------------
# class FeedForward(nn.Module):
#     def __init__(self, dim: int, mult: int = 4, dropout: float = 0.1):
#         super().__init__()
#         hidden = int(mult * dim)
#         self.net = nn.Sequential(
#             nn.Linear(dim, hidden),
#             nn.GELU(),
#             nn.Dropout(dropout),
#             nn.Linear(hidden, dim),
#             nn.Dropout(dropout),
#         )

#     def forward(self, x):
#         return self.net(x)


# # -------------------------
# # 双向 Mamba 的 Residual 单元（pre-norm）
# # -------------------------
# class BiMambaUnit(nn.Module):
#     """
#     Pre-norm 残差块：LN → (双向Mamba或单向Mamba) → 残差 → LN → FFN → 残余
#     """
#     def __init__(
#         self,
#         d_model: int,
#         d_state: int = 16,
#         expand: int = 2,
#         dropout: float = 0.1,
#         ffn_mult: int = 4,
#         bidirectional: bool = True,
#     ):
#         super().__init__()
#         self.d_model = d_model
#         self.bidirectional = bidirectional

#         # 两个方向的 Mamba（或仅前向一个）
#         self.mamba_fwd = Mamba(d_model=d_model, d_state=d_state, expand=expand)
#         self.mamba_bwd = Mamba(d_model=d_model, d_state=d_state, expand=expand) if bidirectional else None

#         # 约束：einops 里的分块需要 d_model 可被 expand 整除
#         assert d_model % expand == 0, f"d_model={d_model} must be divisible by expand={expand}"

#         self.norm1 = nn.LayerNorm(d_model)
#         self.norm2 = nn.LayerNorm(d_model)
#         self.ffn   = FeedForward(d_model, mult=ffn_mult, dropout=dropout)

#         # 双向融合权重（sigmoid 约束到 0~1）
#         self._alpha = nn.Parameter(torch.tensor(0.5))
#         self.dropout = nn.Dropout(dropout)

#     def forward(self, x: torch.Tensor) -> torch.Tensor:
#         """
#         x: [B, L, D]
#         """
#         B, L, D = x.shape
#         if L == 0:
#             return x  # 空序列安全返回

#         h = self.norm1(x)

#         # 前向
#         y_fwd = self.mamba_fwd(h)  # [B, L, D]

#         if self.bidirectional:
#             # 反向：反转序列维 L，跑一遍再翻回
#             h_rev = torch.flip(h, dims=[1])
#             y_bwd = self.mamba_bwd(h_rev)
#             y_bwd = torch.flip(y_bwd, dims=[1])
#             alpha = torch.sigmoid(self._alpha)  # ∈(0,1)
#             y = alpha * y_fwd + (1.0 - alpha) * y_bwd
#         else:
#             y = y_fwd

#         y = self.dropout(y) + x  # 残差1
#         y2 = self.ffn(self.norm2(y))
#         y2 = self.dropout(y2) + y  # 残差2
#         return y2


# # -------------------------
# # 单层 Hypergraph Mamba（加残差 & 归一化）
# # -------------------------
# class HypergraphMambaLayer(nn.Module):
#     """
#     节点 -> 超边 聚合 → BiMambaUnit → 线性映射 → 超边 -> 节点 聚合 → (可选)残差+dropout
#     """
#     def __init__(
#         self,
#         in_channels: int,
#         out_channels: int,
#         heads: int = 1,                 # 预留参数，当前未使用
#         d_state: int = 16,
#         expand: int = 2,
#         dropout: float = 0.1,
#         ffn_mult: int = 4,
#         bidirectional: bool = True,
#         residual: bool = True,
#     ):
#         super().__init__()
#         self.heads = heads
#         self.out_channels = out_channels
#         self.residual = residual

#         # 输入升维到 d_model（这里把 d_model = out_channels）
#         self.linear_in  = nn.Linear(in_channels, out_channels)
#         self.core       = BiMambaUnit(d_model=out_channels, d_state=d_state, expand=expand,
#                                       dropout=dropout, ffn_mult=ffn_mult, bidirectional=bidirectional)
#         self.linear_out = nn.Linear(out_channels, out_channels)

#         # 额外 LN 用于节点侧（聚合后可再规范一次）
#         self.node_norm = nn.LayerNorm(out_channels)
#         self.dropout   = nn.Dropout(dropout)

#     @staticmethod
#     def _to_edge_index(edge_index: torch.Tensor) -> torch.Tensor:
#         """
#         支持 torch.sparse/torch_sparse 的 indices 提取；返回稠密 LongTensor [2, E]。
#         """
#         if not isinstance(edge_index, torch.Tensor):
#             edge_index = edge_index.coalesce().indices()
#         elif edge_index.is_sparse:
#             edge_index = edge_index.to_dense()
#         return edge_index.long()

#     def forward(
#         self,
#         x: torch.Tensor,                # [N, Fin]
#         edge_index: torch.Tensor,       # [2, E]  (node_idx, hyper_idx)
#         edge_attr: Optional[torch.Tensor] = None,
#         edge_weight: Optional[torch.Tensor] = None,
#         num_nodes: Optional[int] = None,
#         num_edges: Optional[int] = None,
#     ) -> torch.Tensor:
#         device = x.device
#         edge_index = self._to_edge_index(edge_index)
#         node_idx  = edge_index[0]
#         hyper_idx = edge_index[1]

#         N = num_nodes if num_nodes is not None else (int(node_idx.max()) + 1 if node_idx.numel() > 0 else x.size(0))
#         E = num_edges if num_edges is not None else (int(hyper_idx.max()) + 1 if hyper_idx.numel() > 0 else 0)

#         # 1) 节点 -> 超边（平均聚合）
#         x_in = self.linear_in(x)                     # [N, D]
#         if E == 0:
#             # 没有超边，直接节点侧归一化+dropout后返回（或恒等）
#             x_out = self.node_norm(x_in)
#             return self.dropout(x_out) if not self.residual else self.dropout(x_out + x_in)

#         hyper_emb = scatter_mean(
#             x_in[node_idx], hyper_idx, dim=0, dim_size=E
#         )                                            # [E, D]

#         # 2) 双向/单向 Mamba（序列维为超边集合）
#         seq = hyper_emb.unsqueeze(0)                 # [1, E, D]
#         seq = self.core(seq)                         # [1, E, D]
#         h = seq.squeeze(0)                           # [E, D]

#         # 3) 线性映射
#         h = self.linear_out(h)                       # [E, D]

#         # 4) 超边 -> 节点（平均聚合）
#         node_emb = scatter_mean(
#             h[hyper_idx], node_idx, dim=0, dim_size=N
#         )                                            # [N, D]

#         # 5) 节点侧归一化 + 残差 + dropout
#         node_emb = self.node_norm(node_emb)
#         if self.residual and node_emb.shape == x_in.shape:
#             node_emb = node_emb + x_in
#         return self.dropout(node_emb)


# # -------------------------
# # 多层 Hypergraph Mamba（堆叠 + 残差 + 归一化）
# # -------------------------
# class Hypergraphmamba(nn.Module):
#     def __init__(
#         self,
#         in_channels: int,
#         out_channels: int,
#         hidden_dim: int = 128,
#         num_heads: Union[int, List[int]] = 4,
#         n_layers: int = 2,
#         d_state: int = 16,
#         expand: int = 2,
#         dropout: float = 0.1,
#         norm: str = "layer",            # "layer" | "batch" | "none"
#         residual: bool = True,
#         ffn_mult: int = 4,
#         bidirectional: bool = True,
#     ):
#         super().__init__()
#         self.n_layers  = n_layers
#         self.residual  = residual
#         self.hidden_dim = hidden_dim

#         # 统一 heads 形态（暂未在本实现中使用，但保留接口）
#         if isinstance(num_heads, int):
#             self.heads = [num_heads] * n_layers
#         elif isinstance(num_heads, (list, tuple)) and len(num_heads) == n_layers:
#             self.heads = list(num_heads)
#         else:
#             raise ValueError(f"num_heads must be int or list of length {n_layers}, got {num_heads}")

#         # 构建每层
#         self.layers = nn.ModuleList()
#         self.norms  = nn.ModuleList()

#         for l in range(n_layers):
#             in_c = in_channels if l == 0 else hidden_dim
#             self.layers.append(
#                 HypergraphMambaLayer(
#                     in_channels=in_c,
#                     out_channels=hidden_dim,   # d_model = hidden_dim
#                     heads=self.heads[l],
#                     d_state=d_state,
#                     expand=expand,
#                     dropout=dropout,
#                     ffn_mult=ffn_mult,
#                     bidirectional=bidirectional,
#                     residual=True,            # 每层内有自身 residual
#                 )
#             )
#             if norm == "layer":
#                 self.norms.append(nn.LayerNorm(hidden_dim))
#             elif norm == "batch":
#                 self.norms.append(nn.BatchNorm1d(hidden_dim))
#             else:
#                 self.norms.append(nn.Identity())

#         self.out_proj = nn.Linear(hidden_dim, out_channels)

#     def forward(
#         self,
#         x: torch.Tensor,
#         edge_index: torch.Tensor,
#         edge_attr: Optional[torch.Tensor] = None,
#         edge_weight: Optional[torch.Tensor] = None,
#         num_nodes: Optional[int] = None,
#         num_edges: Optional[int] = None,
#     ) -> torch.Tensor:
#         out = x
#         for i, layer in enumerate(self.layers):
#             prev = out
#             out = layer(out, edge_index, edge_attr=edge_attr, edge_weight=edge_weight,
#                         num_nodes=num_nodes, num_edges=num_edges)
#             # 顶层残差（可选）：如果你希望跨层也残差
#             if self.residual and out.shape == prev.shape:
#                 out = out + prev
#             # 层后归一化
#             # 注意：BatchNorm1d 需要 [N, C] 的 batch 维N，已满足
#             out = self.norms[i](out)

#         return self.out_proj(out)


# # # -------------------------
# # # Smoke Test
# # # -------------------------
# # if __name__ == "__main__":
# #     x = torch.randn(5, 8).cuda()  # [num_nodes, in_channels]
# #     edge_index = torch.tensor([
# #         [0, 1, 2, 3, 4, 0, 2],  # node_idx
# #         [0, 0, 1, 1, 2, 2, 2]   # hyper_idx
# #     ]).cuda()
# #     edge_weight = torch.tensor([1.0, 0.5, 1.0, 0.8, 1.2, 0.7, 1.0]).cuda()

# #     model = Hypergraphmamba(
# #         in_channels=8,
# #         out_channels=128,
# #         hidden_dim=64,
# #         num_heads=4,
# #         n_layers=2,
# #         dropout=0.1,
# #         use_edge_norm=False
# #     ).cuda()

# #     out = model(x, edge_index, edge_weight=edge_weight)
# #     print('out', out.shape)  # [num_nodes, 128]