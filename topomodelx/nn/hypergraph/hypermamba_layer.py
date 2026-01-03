from typing import Literal
import torch
import torch.nn as nn

from topomodelx.base.message_passing import MessagePassing
from mamba_ssm import Mamba


import torch
import torch.nn as nn
import torch.nn.functional as F

from topomodelx.base.message_passing import MessagePassing
from mamba_ssm import Mamba


# ------------------------------
# DropPath
# ------------------------------
class DropPath(nn.Module):
    def __init__(self, drop_prob=0.0):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep = 1 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        r = keep + torch.rand(shape, dtype=x.dtype, device=x.device)
        r.floor_()
        return x / keep * r



class MambaBlock(nn.Module):
    """
    PreNorm Mamba residual block:
        x -> LN -> Mamba -> Dropout -> x + h
    """

    def __init__(
        self,
        d_model,       # <<<<<< 改名为 d_model，与 Mamba 一致
        d_state=16,
        d_conv=4,
        expand=2,
        dropout=0.1,
        drop_path=0.0,
    ):
        super().__init__()

        self.norm = nn.LayerNorm(d_model)

        self.mamba = Mamba(
            d_model=d_model,
            d_state=d_state,
            d_conv=d_conv,
            expand=expand,
        )

        self.dropout = nn.Dropout(dropout)
        self.drop_path = DropPath(drop_path)

    def forward(self, x):
        """
        x: [L, D] 或 [B, L, D]
        """
        h = self.mamba(self.norm(x))
        h = self.dropout(h)
        return x + self.drop_path(h)





# ------------------------------
# Hypergraph Mamba Layer
# (NO ATTENTION)
# ------------------------------
class HypermambaLayer(MessagePassing):
    """
    Pure Hypergraph-Mamba:
        Node --(B1^T)--> Edge --(Mamba)--> Edge --(B1)--> Node --(Mamba)--> Output Node
    """

    def __init__(
        self,
        in_channels,
        hidden_channels,
        initialization="xavier_uniform",
        initialization_gain=1.414,
        node_mamba=True,
        edge_mamba=True,
        d_state=16,
        d_conv=4,
        expand=2,
        dropout=0.1,
        drop_path=0.0,
        update_func="relu",
           **kwargs,
    ):
        super().__init__(initialization=initialization, initialization_gain=initialization_gain)

        self.in_channels = in_channels
        self.hidden_channels = hidden_channels
        self.update_func = update_func

        # Node projection: x_0 -> hidden
        self.node_in = nn.Linear(in_channels, hidden_channels)

        # ----- Optional Mamba on node features -----
        self.node_mamba_enabled = node_mamba
        if node_mamba:
            self.node_mamba = MambaBlock(
                dim=hidden_channels,
                d_state=d_state,
                d_conv=d_conv,
                expand=expand,
                dropout=dropout,
                drop_path=drop_path,
            )

        # ----- Optional Mamba on edge features -----
        self.edge_mamba_enabled = edge_mamba
        if edge_mamba:
            self.edge_mamba = MambaBlock(
                dim=hidden_channels,
                d_state=d_state,
                d_conv=d_conv,
                expand=expand,
                dropout=dropout,
                drop_path=drop_path,
            )

        # Output projector for nodes
        self.node_out = nn.Linear(hidden_channels, hidden_channels)

        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.node_in.weight, gain=self.initialization_gain)
        nn.init.xavier_uniform_(self.node_out.weight, gain=self.initialization_gain)

    # activation
    def _act(self, x):
        if self.update_func == "relu":
            return F.relu(x)
        if self.update_func == "sigmoid":
            return torch.sigmoid(x)
        return x

    # ------------------------------
    # Forward
    # ------------------------------
    def forward(self, x_0, incidence_1):
        """
        x_0: [N, Cin]
        incidence_1: sparse [N, E]
        returns: [N, hidden], [E, hidden]
        """
        # ---- 1) Node projection ----
        x_0 = self.node_in(x_0)   # [N, hidden]

        # ---- 2) Node Mamba ----
        if self.node_mamba_enabled:
            x_0 = self.node_mamba(x_0.unsqueeze(0)).squeeze(0)

        # ---- 3) Node -> Edge: x1 = B1^T x0 ----
        x_1 = incidence_1.t() @ x_0      # [E, hidden]

        # ---- 4) Edge Mamba ----
        if self.edge_mamba_enabled:
            x_1 = self.edge_mamba(x_1.unsqueeze(0)).squeeze(0)

        # ---- 5) Edge -> Node: x0' = B1 x1 ----
        x_0_new = incidence_1 @ x_1      # [N, hidden]

        # ---- 6) Node refine ----
        x_0_new = self.node_out(x_0_new)

        return self._act(x_0_new), x_1



import torch
import torch.nn as nn
import torch.nn.functional as F

from typing import Optional, Literal
from topomodelx.base.message_passing import MessagePassing
from mamba_ssm import Mamba

_try_scatter = True
try:
    from torch_scatter import scatter_add as ts_scatter_add
except Exception:
    _try_scatter = False


# ============================================================
# Utility: Scatter Add
# ============================================================
def scatter_add(src: torch.Tensor, index: torch.Tensor, dim: int = 0, dim_size: Optional[int] = None):
    if _try_scatter:
        return ts_scatter_add(src, index, dim=dim, dim_size=dim_size)
    else:
        if dim_size is None:
            dim_size = int(index.max().item()) + 1
        out = src.new_zeros((dim_size, src.size(1)))
        idx = index.view(-1, 1).expand(-1, src.size(1))
        out.scatter_add_(dim, idx, src)
        return out


# ============================================================
# Stochastic Depth (DropPath)
# ============================================================
class DropPath(nn.Module):
    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep_prob = 1 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
        random_tensor.floor_()
        return x / keep_prob * random_tensor


# ============================================================
# Mamba Residual Block (Pre-LN)
# ============================================================
class MambaBlock(nn.Module):
    """
    Pre-LN residual block:
        x -> LN -> Mamba -> Dropout -> DropPath -> +x
    """

    def __init__(self, d_model, mamba_state, mamba_conv, dropout=0.1, drop_path=0.1):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)

        self.mamba = Mamba(
            d_model=d_model,
            d_state=mamba_state,
            d_conv=mamba_conv,
            expand=2,
        )

        self.dropout = nn.Dropout(dropout)
        self.drop_path = DropPath(drop_path)

    def forward(self, x):
        h = self.mamba(self.norm(x))
        h = self.dropout(h)
        return x + self.drop_path(h)


# ============================================================
# Bi-HyperMamba Layer (Optimized)
# ============================================================
class BiHypermambaLayer(MessagePassing):
    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        update_func: str = "relu",
        initialization: Literal["xavier_uniform", "xavier_normal"] = "xavier_uniform",
        initialization_gain: float = 1.414,
        dropout: float = 0.1,
        use_layernorm: bool = True,
        residual: bool = True,
        mamba_state: int = 32,
        mamba_conv: int = 4,
        use_edge_attention: bool = False,
        drop_path: float = 0.1,
    ):

        super().__init__(initialization=initialization, initialization_gain=initialization_gain)

        self.in_channels = in_channels
        self.hidden_channels = hidden_channels
        self.update_func = update_func
        self.use_layernorm = use_layernorm
        self.residual = residual
        self.use_edge_attention = use_edge_attention

        # --------------------------------------------------------
        # Node projection
        # --------------------------------------------------------
        self.node_in_proj = nn.Linear(in_channels, hidden_channels, bias=False)

        # --------------------------------------------------------
        # Edge Mamba + Node Mamba
        # --------------------------------------------------------
        self.edge_mamba = MambaBlock(
            d_model=hidden_channels,
            mamba_state=mamba_state,
            mamba_conv=mamba_conv,
            dropout=dropout,
            drop_path=drop_path,
        )
        self.node_mamba = MambaBlock(
            d_model=hidden_channels,
            mamba_state=mamba_state,
            mamba_conv=mamba_conv,
            dropout=dropout,
            drop_path=drop_path,
        )

        # --------------------------------------------------------
        # Output projections
        # --------------------------------------------------------
        self.edge_out_proj = nn.Linear(hidden_channels, hidden_channels)

        # concat(agg_from_edges, agg_twohop) → hidden
        self.node_cat_proj = nn.Linear(2 * hidden_channels, hidden_channels)

        # residual proj (only used if needed)
        self.res_proj = nn.Linear(hidden_channels, hidden_channels)

        if use_layernorm:
            self.node_norm = nn.LayerNorm(hidden_channels)
            self.edge_norm = nn.LayerNorm(hidden_channels)

        self.dropout = nn.Dropout(dropout)
        self.reset_parameters()

    # ------------------------------------------------------------
    # Utils
    # ------------------------------------------------------------
    def reset_parameters(self):
        nn.init.xavier_uniform_(self.node_in_proj.weight)
        nn.init.xavier_uniform_(self.edge_out_proj.weight)
        nn.init.xavier_uniform_(self.node_cat_proj.weight)
        nn.init.xavier_uniform_(self.res_proj.weight)

    def _act(self, x):
        if self.update_func == "relu":
            return F.relu(x)
        if self.update_func == "sigmoid":
            return torch.sigmoid(x)
        return x

    # ------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------
    def forward(self, x_0: torch.Tensor, incidence_1: torch.sparse_coo_tensor,
                edge_attr: Optional[torch.Tensor] = None, edge_weight: Optional[torch.Tensor] = None):

        device = x_0.device
        idx = incidence_1.indices()
        node_idx = idx[0]
        edge_idx = idx[1]

        n_nodes, n_edges = incidence_1.size()

        inc_vals = incidence_1.values()

        # --------------------------------------------------------
        # 1) Node projection
        # --------------------------------------------------------
        node_hidden = self.node_in_proj(x_0)  # [n_nodes, hidden]

        # --------------------------------------------------------
        # 2) Node → Edge aggregation
        # --------------------------------------------------------
        msg = node_hidden[node_idx] * inc_vals.view(-1, 1)

        if edge_weight is not None:
            if edge_weight.numel() == n_edges:
                msg = msg * edge_weight[edge_idx].view(-1, 1)
            else:
                msg = msg * edge_weight.view(-1, 1)

        # edge_attr (optional)
        if edge_attr is not None:
            if not hasattr(self, "edge_proj"):
                self.edge_proj = nn.Linear(edge_attr.size(1), self.hidden_channels).to(device)
            msg += self.edge_proj(edge_attr)[edge_idx]

        agg_edges = scatter_add(msg, edge_idx, dim=0, dim_size=n_edges)
        deg_edges = scatter_add(torch.ones_like(inc_vals, dtype=torch.float).view(-1, 1),
                                edge_idx, dim=0, dim_size=n_edges).clamp(min=1.0)
        agg_edges /= deg_edges

        # --------------------------------------------------------
        # 3) Edge Mamba
        # --------------------------------------------------------
        edge_seq = agg_edges.unsqueeze(1)
        edge_emb = self.edge_mamba(edge_seq).squeeze(1)
        if self.use_layernorm:
            edge_emb = self.edge_norm(edge_emb)
        edge_emb = self.dropout(edge_emb)
        edge_out = self.edge_out_proj(edge_emb)

        # --------------------------------------------------------
        # 4) Edge → Node aggregation
        # --------------------------------------------------------
        edge_msg = edge_emb[edge_idx] * inc_vals.view(-1, 1)
        agg_from_edges = scatter_add(edge_msg, node_idx, dim=0, dim_size=n_nodes)

        deg_node = scatter_add(torch.ones_like(inc_vals).view(-1, 1),
                               node_idx, dim=0, dim_size=n_nodes).clamp(min=1.0)
        agg_from_edges /= deg_node

        # --------------------------------------------------------
        # 5) Two-hop aggregation: node→edge→node
        # --------------------------------------------------------
        twohop_edges = incidence_1.t() @ node_hidden
        twohop_msgs = twohop_edges[edge_idx] * inc_vals.view(-1, 1)
        agg_twohop = scatter_add(twohop_msgs, node_idx, dim=0, dim_size=n_nodes)
        agg_twohop /= deg_node

        # --------------------------------------------------------
        # 6) Node-level Mamba
        # --------------------------------------------------------
        node_cat = torch.cat([agg_from_edges, agg_twohop], dim=1)
        node_cat_h = self.node_cat_proj(node_cat)

        node_seq = node_cat_h.unsqueeze(1)
        node_out = self.node_mamba(node_seq).squeeze(1)

        if self.use_layernorm:
            node_out = self.node_norm(node_out)
        node_out = self.dropout(node_out)

        # residual
        if self.residual:
            node_out = node_out + self.res_proj(node_hidden)

        node_out = self._act(node_out)

        return node_out, edge_out



"""UniGCNII layer with optional Hypergraph-Mamba (minimal intrusion)."""
import torch
import torch.nn as nn

from topomodelx.base.conv import Conv


# -------------------------
# Minimal Mamba Block
# -------------------------
class SimpleMambaBlock(nn.Module):
    """
    Minimal Mamba-style block for feature dynamics.
    Input/Output: [*, C]
    """

    def __init__(self, channels):
        super().__init__()
        self.in_proj = nn.Linear(channels, channels, bias=False)
        self.out_proj = nn.Linear(channels, channels, bias=False)

        # simple per-dimension parameters (toy SSM-like)
        self.A = nn.Parameter(torch.randn(channels))
        self.B = nn.Parameter(torch.randn(channels))
        self.C = nn.Parameter(torch.randn(channels))

    def forward(self, x):
        # x: [..., C]
        h = self.in_proj(x)                       # linear projection
        s = torch.sigmoid(h * self.B) * self.A    # simple state gating
        y = h + s * self.C                        # combine
        return self.out_proj(y)                   # project back


# -------------------------
# Hypergraph-Mamba Block
# -------------------------
class HyperMambaBlock(nn.Module):
    """
    Hypergraph-aware Mamba:
      - refine hyperedge features x_edge using both x_edge and aggregated node-context.
      - incidence: dense tensor shape (num_nodes, num_edges) or sparse with .to_dense()
    """

    def __init__(self, edge_channels, node_channels=None, hidden_channels=None):
        """
        edge_channels: channels of x_1 (edges)
        node_channels: channels of x_0 (nodes). If None, assume same as edge_channels.
        hidden_channels: internal hidden dim for mamba; if None, use edge_channels
        """
        super().__init__()
        node_channels = edge_channels if node_channels is None else node_channels
        hidden_channels = edge_channels if hidden_channels is None else hidden_channels

        # project concatenated [edge_feat || aggregated_node_context] -> hidden_channels
        self.cat_proj = nn.Linear(edge_channels + node_channels, hidden_channels, bias=False)
        self.mamba = SimpleMambaBlock(hidden_channels)
        # project back to edge_channels
        self.out_proj = nn.Linear(hidden_channels, edge_channels, bias=False)

    def forward(self, x_edge, x_node, incidence):
        """
        x_edge: [num_edges, edge_channels]
        x_node: [num_nodes, node_channels]
        incidence: [num_nodes, num_edges] (can be sparse or dense)
        """
        # ensure dense for matmul (acceptable for most moderate-sized hypergraphs)
        if hasattr(incidence, "to_dense"):
            inc = incidence.to_dense()
        else:
            inc = incidence

        # aggregated node context per edge: (num_edges, node_channels)
        # each edge z gets sum of its nodes' features
        node_context = torch.matmul(inc.transpose(0, 1), x_node)  # [num_edges, node_channels]

        # normalize by edge size to get mean context (avoid scale issues)
        edge_sizes = torch.sum(inc, dim=0).clamp(min=1.0).unsqueeze(-1)  # [num_edges, 1]
        node_context = node_context / edge_sizes

        # concat with existing x_edge and project
        cat = torch.cat([x_edge, node_context], dim=-1)  # [num_edges, edge_ch + node_ch]
        h = self.cat_proj(cat)                           # [num_edges, hidden]
        h = self.mamba(h)                                # dynamic refinement
        out = self.out_proj(h)                           # [num_edges, edge_channels]

        # residual connection (keep stability)
        return x_edge + out


class UniMambaLayer(nn.Module):
    def __init__(
        self,
        in_channels,
        hidden_channels,
        alpha: float,
        beta: float,
        use_norm=False,
        use_hyper_mamba: bool = True,    # <-- 新增开关
        mamba_hidden: int = None,
        **kwargs,
    ) -> None:
        super().__init__()

        self.alpha = alpha
        self.beta = beta
        self.use_norm = use_norm
        self.use_hyper_mamba = use_hyper_mamba

        # original modules
        self.linear = nn.Linear(in_channels, hidden_channels, bias=False)
        self.conv = Conv(
            in_channels=in_channels,
            out_channels=in_channels,
            with_linear_transform=False,
        )

        # Hyper-Mamba block (operates on edge features x_1)
        if self.use_hyper_mamba:
            # we assume x_1 has same channel dim as in_channels
            self.hyper_mamba = HyperMambaBlock(
                edge_channels=in_channels,
                node_channels=in_channels,
                hidden_channels=mamba_hidden or in_channels,
            )

    def reset_parameters(self):
        self.linear.reset_parameters()
        if self.use_hyper_mamba:
            for p in self.hyper_mamba.parameters():
                if p.dim() > 1:
                    nn.init.xavier_uniform_(p)

    def forward(self, x_0, incidence_1, x_skip=None):
        """
        x_0: [num_nodes, in_channels]
        incidence_1: [num_nodes, num_edges]
        """
        x_skip = x_0 if x_skip is None else x_skip
        incidence_1_transpose = incidence_1.transpose(0, 1)

        # First message without any learning or parameters
        x_1 = self.conv(x_0, incidence_1_transpose)  # [num_edges, in_channels]

        # ---------------------------
        # ★ Hypergraph-Mamba insertion
        # refine x_1 using node contexts
        # ---------------------------
        if self.use_hyper_mamba:
            x_1 = self.hyper_mamba(x_1, x_0, incidence_1)  # [num_edges, in_channels]

        # Compute node and edge degrees for normalization.
        node_degree = torch.sum(incidence_1.to_dense(), dim=1)

        # check if the node degrees are positive
        assert torch.all(
            node_degree > 0
        ), "Node degrees should be positive (at least self-loops should be included).)"

        # Average node degree for each edge.
        edge_degree = torch.sum(torch.diag(node_degree) @ incidence_1, dim=0)
        assert torch.all(
            edge_degree > 0
        ), "Edge degrees should be positive (every edge needs at least one node it is connecting)."
        edge_degree = edge_degree / torch.sum(incidence_1.to_dense(), dim=0)

        # Second message normalized with node and edge degrees (using broadcasting)
        x_0 = (1 / torch.sqrt(node_degree).unsqueeze(-1)) * self.conv(
            x_1, incidence_1 @ torch.diag(1 / torch.sqrt(edge_degree))
        )

        # Introduce skip connections with hyperparameter alpha and beta
        x_combined = ((1 - self.alpha) * x_0) + (self.alpha * x_skip)
        x_0 = ((1 - self.beta) * x_combined) + self.beta * self.linear(x_combined)

        if self.use_norm:
            rownorm = x_0.detach().norm(dim=1, keepdim=True)
            scale = rownorm.pow(-1)
            scale[torch.isinf(scale)] = 0.0
            x_0 = x_0 * scale

        return x_0, x_1





 

class MultiHeadMambalayer(nn.Module):
    """
    Multi-head version of BiHypermambaLayer.

    使用方式：
        - 输入输出接口与 BiHypermambaLayer 完全一致：
              forward(x_0, incidence_1) -> (x_0, x_1)
        - 内部把 BiHypermambaLayer 当作一个 head，
          默认复制 num_heads=4 个 head，并行计算后在特征维上拼接。

    参数
    ----
    in_channels : int
        输入节点特征维度（与原 BiHypermambaLayer 一致）。
    hidden_channels : int
        Multi-head 最终输出的维度。
        注意：内部每个 head 的输出维度 = hidden_channels // num_heads，
              多个 head 拼接后恢复为 hidden_channels。
    num_heads : int, default = 4
        多头数。
    **kwargs :
        直接传给 BiHypermambaLayer 的其他参数。

    要求
    ----
    hidden_channels % num_heads == 0
        确保可以平均分给每个 head。
    """

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        num_heads: int = 4,
        **kwargs,
    ):
        super().__init__()

        assert hidden_channels % num_heads == 0, \
            f"hidden_channels={hidden_channels} 必须能被 num_heads={num_heads} 整除"

        self.in_channels = in_channels
        self.hidden_channels = hidden_channels
        self.num_heads = num_heads

        # 每个 head 的输出维度
        head_hidden_channels = hidden_channels // num_heads
        self.head_hidden_channels = head_hidden_channels

        # ---------------------------------------------------------------------
        # 4 个并行的 BiHypermambaLayer，每个作为一个 head
        # ---------------------------------------------------------------------
        self.heads = nn.ModuleList([
            BiHypermambaLayer(
                in_channels=in_channels,
                hidden_channels=head_hidden_channels,
                **kwargs,
            )
            for _ in range(num_heads)
        ])

    def forward(self, x_0: torch.Tensor, incidence_1: torch.Tensor):
        """
        Parameters
        ----------
        x_0 : (n_nodes, in_channels)
            节点特征。
        incidence_1 : (n_nodes, n_edges), sparse tensor
            点-超边的关联矩阵。

        Returns
        -------
        x_0_out : (n_nodes, hidden_channels)
            多头后拼接得到的节点表示。
        x_1_out : (n_edges, hidden_channels)
            多头后拼接得到的超边表示。
        """
        x0_heads = []
        x1_heads = []

        # 所有 head 共用同一个输入 x_0, incidence_1
        for head in self.heads:
            x0_h, x1_h = head(x_0, incidence_1)
            x0_heads.append(x0_h)  # (n_nodes, head_hidden_channels)
            x1_heads.append(x1_h)  # (n_edges, head_hidden_channels)

        # 在特征维度拼接 → (n_nodes, num_heads * head_hidden_channels)
        x0_out = torch.cat(x0_heads, dim=-1)
        x1_out = torch.cat(x1_heads, dim=-1)

        # 这里保证 x0_out / x1_out 的维度 是 hidden_channels
        # 因为 hidden_channels = num_heads * head_hidden_channels
        return x0_out, x1_out
