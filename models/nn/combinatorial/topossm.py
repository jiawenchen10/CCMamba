import torch
from torch_geometric.utils import to_dense_batch
from torch_geometric.nn import GCNConv
from mamba_ssm import Mamba
from topobench.data.utils import get_routes_from_neighborhoods
from torch_geometric.data import Data

import torch
import torch.nn.functional as F
 



class RouteMamba(torch.nn.Module):
    def __init__(
        self,
        channels,
        d_state=16,
        d_conv=4,
        expand=2,
        dropout=0.0,
        use_edge_attr=False,
    ):
        super().__init__()
        self.channels = channels
        self.use_edge_attr = use_edge_attr

        # local GCN block
        self.norm_local = torch.nn.LayerNorm(channels)
        self.local_gcn = GCNConv(
            channels,
            channels,
            add_self_loops=False,
            normalize=True,
        )
        self.local_dropout = torch.nn.Dropout(dropout)

        # bidirectional Mamba
        self.norm_mamba = torch.nn.LayerNorm(channels)
        self.mamba_fwd = Mamba(
            d_model=channels,
            d_state=d_state,
            d_conv=d_conv,
            expand=expand,
        )
        self.mamba_bwd = Mamba(
            d_model=channels,
            d_state=d_state,
            d_conv=d_conv,
            expand=expand,
        )

        # fuse forward / backward outputs
        self.bi_proj = torch.nn.Sequential(
            torch.nn.Linear(2 * channels, channels),
            torch.nn.Dropout(dropout),
        )

        # FFN
        self.norm_ffn = torch.nn.LayerNorm(channels)
        self.ffn = torch.nn.Sequential(
            torch.nn.Linear(channels, 2 * channels),
            torch.nn.GELU(),
            torch.nn.Dropout(dropout),
            torch.nn.Linear(2 * channels, channels),
            torch.nn.Dropout(dropout),
        )

    @staticmethod
    def reverse_valid_tokens(x_dense, mask):
        """
        Reverse only valid tokens in each sequence.
        x_dense: [B, L, C]
        mask:    [B, L]
        """
        x_rev = x_dense.clone()
        lengths = mask.sum(dim=1)

        for b in range(x_dense.size(0)):
            l = int(lengths[b].item())
            if l > 0:
                x_rev[b, :l] = torch.flip(x_dense[b, :l], dims=[0])

        return x_rev

    def forward(self, x, edge_index, batch, edge_attr=None):
        # 1) local topology-aware GCN
        x_norm = self.norm_local(x)

        # GCNConv 更适合吃标量 edge_weight，而不是高维 edge_attr
        edge_weight = None
        if self.use_edge_attr and edge_attr is not None:
            if edge_attr.dim() == 1:
                edge_weight = edge_attr
            elif edge_attr.dim() == 2 and edge_attr.size(-1) == 1:
                edge_weight = edge_attr.squeeze(-1)

        x_local = self.local_gcn(x_norm, edge_index, edge_weight=edge_weight)
        x = x + self.local_dropout(x_local)

        # 2) pack to dense sequences
        x_dense, mask = to_dense_batch(x, batch)   # [B, L, C]

        # 3) bidirectional Mamba
        x_dense_norm = self.norm_mamba(x_dense)

        y_fwd = self.mamba_fwd(x_dense_norm)

        x_rev = self.reverse_valid_tokens(x_dense_norm, mask)
        y_bwd_rev = self.mamba_bwd(x_rev)
        y_bwd = self.reverse_valid_tokens(y_bwd_rev, mask)

        # 4) fuse forward / backward outputs
        y_bi = self.bi_proj(torch.cat([y_fwd, y_bwd], dim=-1))
        x_dense = x_dense + y_bi

        # 5) FFN
        x_dense = x_dense + self.ffn(self.norm_ffn(x_dense))

        # 6) unpack
        return x_dense[mask]
    
    

class TopoTuneMamba(torch.nn.Module):
    """
    TopoTune-style backbone with route-wise bidirectional Mamba modules.

    保持原始 TopoTune 的基本逻辑：
    - neighborhoods -> routes
    - 每层每条 route 一个子模块
    - 同目标 rank 的 route 输出求和
    - 激活后写回 batch.x_k
    """

    def __init__(
        self,
        hidden_channels,
        neighborhoods,
        layers,
        use_edge_attr,
        activation,
        d_state=16,
        d_conv=4,
        expand=2,
        dropout=0.0,
        route_fusion="sum",
        residual_update=True,
    ):
        super().__init__()
        self.routes = get_routes_from_neighborhoods(neighborhoods)
        self.neighborhoods = neighborhoods
        self.layers = layers
        self.use_edge_attr = use_edge_attr
        self.activation = activation
        self.max_rank = max(max(route) for route in self.routes)
        route_fusion = route_fusion.lower().replace("-", "_")
        aliases = {
            "add": "sum",
            "avg": "mean",
            "attention": "attention",
            "attention_weighted": "attention",
            "softmax": "attention",
        }
        self.route_fusion = aliases.get(route_fusion, route_fusion)
        valid_fusions = {"sum", "mean", "max", "attention"}
        if self.route_fusion not in valid_fusions:
            raise ValueError(
                f"Unknown route_fusion={route_fusion!r}; expected one of "
                f"{sorted(valid_fusions)}."
            )
        self.residual_update = residual_update
        self.rank_dropout = torch.nn.Dropout(dropout)

        self.graph_routes = torch.nn.ModuleList()
        num_routes = len(self.routes)

        for _ in range(self.layers):
            layer_routes = torch.nn.ModuleList()
            for _ in range(num_routes):
                layer_routes.append(
                    RouteMamba(
                        channels=hidden_channels,
                        d_state=d_state,
                        d_conv=d_conv,
                        expand=expand,
                        dropout=dropout,
                        use_edge_attr=use_edge_attr,
                    )
                )
            self.graph_routes.append(layer_routes)

        dst_rank_route_indices = {}
        for route_index, (_, dst_rank) in enumerate(self.routes):
            dst_rank_route_indices.setdefault(dst_rank, []).append(route_index)
        self._dst_rank_route_indices = dst_rank_route_indices

        self.route_gates = torch.nn.ParameterDict()
        if self.route_fusion == "attention":
            for layer_idx in range(self.layers):
                for dst_rank, route_indices in dst_rank_route_indices.items():
                    if len(route_indices) <= 1:
                        continue
                    key = f"layer{layer_idx}_rank{dst_rank}"
                    self.route_gates[key] = torch.nn.Parameter(
                        torch.zeros(len(route_indices))
                    )

        self.rank_norms = torch.nn.ModuleList(
            torch.nn.ModuleList(
                [torch.nn.LayerNorm(hidden_channels) for _ in range(self.max_rank + 1)]
            )
            for _ in range(self.layers)
        )

        self.hidden_channels = hidden_channels
        self.out_channels = hidden_channels

    def get_nbhd_cache(self, params):
        """
        缓存跨 rank neighborhood 的 lifted graph 索引。
        """
        nbhd_cache = {}

        for neighborhood, route in zip(self.neighborhoods, self.routes, strict=False):
            src_rank, dst_rank = route

            if src_rank != dst_rank and (src_rank, dst_rank) not in nbhd_cache:
                rel = getattr(params, neighborhood).coalesce()
                n_dst_nodes = getattr(params, f"x_{dst_rank}").shape[0]

                nbhd_cache[(src_rank, dst_rank)] = interrank_boundary_index(
                    getattr(params, f"x_{src_rank}"),
                    rel.indices(),
                    n_dst_nodes,
                )

        return nbhd_cache

    def intrarank_expand(self, params, src_rank, nbhd, membership):
        """
        构造同 rank 的 route 图。
        """
        sparse_adj = getattr(params, nbhd).coalesce()
        device = getattr(params, f"x_{src_rank}").device

        batch_route = Data(
            x=getattr(params, f"x_{src_rank}"),
            edge_index=sparse_adj.indices(),
            edge_weight=sparse_adj.values(),
            edge_attr=sparse_adj.values(),
            batch=membership[src_rank].to(device),
        )
        return batch_route

    def intrarank_mamba_forward(self, batch_route, layer_idx, route_index):
        """
        单层、单 route 的同 rank Mamba 前向。
        """
        if batch_route.x.shape[0] < 2:
            return batch_route.x

        out = self.graph_routes[layer_idx][route_index](
            x=batch_route.x,
            edge_index=batch_route.edge_index,
            batch=batch_route.batch,
            edge_attr=batch_route.edge_attr if self.use_edge_attr else None,
        )
        return out

    def interrank_expand(self, params, src_rank, dst_rank, nbhd_cache, membership):
        """
        构造跨 rank 的 lifted Hasse graph。
        """
        src_batch = membership[src_rank]
        dst_batch = membership[dst_rank]
        edge_index, edge_attr = nbhd_cache

        device = getattr(params, f"x_{src_rank}").device
        feat_on_dst = torch.zeros_like(getattr(params, f"x_{dst_rank}"))
        x_in = torch.vstack([feat_on_dst, getattr(params, f"x_{src_rank}")])

        batch_expanded = torch.cat([dst_batch, src_batch], dim=0)

        batch_route = Data(
            x=x_in,
            edge_index=edge_index.to(device),
            edge_attr=edge_attr.to(device),
            edge_weight=edge_attr.to(device),
            batch=batch_expanded.to(device),
        )
        return batch_route

    def interrank_mamba_forward(
        self, batch_route, layer_idx, route_index, n_dst_cells
    ):
        """
        单层、单 route 的跨 rank Mamba 前向。
        只取前 n_dst_cells 个节点，作为目标 rank 的更新结果。
        """
        expanded_out = self.graph_routes[layer_idx][route_index](
            x=batch_route.x,
            edge_index=batch_route.edge_index,
            batch=batch_route.batch,
            edge_attr=batch_route.edge_attr if self.use_edge_attr else None,
        )
        out = expanded_out[:n_dst_cells]
        return out

    def aggregate_inter_nbhd(self, x_out_per_route, layer_idx=0):
        """
        Fuse all route outputs that target the same rank.

        A combinatorial complex can send several typed relations into one rank.
        ``sum`` is the manuscript/default Combiner and deliberately remains
        unnormalized. ``mean``, element-wise ``max``, and learned
        attention-weighted fusion are ablation alternatives.
        """
        x_out_per_rank = {}
        for dst_rank, route_indices in self._dst_rank_route_indices.items():
            available = [idx for idx in route_indices if idx in x_out_per_route]
            if not available:
                continue
            if len(available) == 1:
                x_out_per_rank[dst_rank] = x_out_per_route[available[0]]
                continue

            if self.route_fusion in {"sum", "mean"}:
                acc = None
                for route_index in available:
                    term = x_out_per_route[route_index]
                    acc = term if acc is None else acc + term
                if self.route_fusion == "mean":
                    acc = acc / len(available)
                x_out_per_rank[dst_rank] = acc
                continue

            if self.route_fusion == "max":
                x_out_per_rank[dst_rank] = torch.stack(
                    [x_out_per_route[idx] for idx in available], dim=0
                ).amax(dim=0)
                continue

            key = f"layer{layer_idx}_rank{dst_rank}"
            if key in self.route_gates:
                all_indices = self._dst_rank_route_indices[dst_rank]
                selected = [
                    pos
                    for pos, route_index in enumerate(all_indices)
                    if route_index in available
                ]
                gate_logits = self.route_gates[key][
                    torch.tensor(selected, device=self.route_gates[key].device)
                ]
                weights = torch.softmax(gate_logits, dim=0)
            else:
                weights = torch.full(
                    (len(available),),
                    1.0 / len(available),
                    device=x_out_per_route[available[0]].device,
                )

            acc = None
            for weight, route_index in zip(weights, available, strict=False):
                term = weight.to(x_out_per_route[route_index].device) * x_out_per_route[route_index]
                acc = term if acc is None else acc + term
            x_out_per_rank[dst_rank] = acc
        return x_out_per_rank

    def generate_membership_vectors(self, batch: Data):
        """
        根据 batch.cell_statistics 生成每个 rank 的 membership 向量。
        """
        max_dim = batch.cell_statistics.shape[1]
        cell_statistics = batch.cell_statistics
        device = batch.cell_statistics.device

        membership = {
            j: torch.tensor(
                [
                    elem
                    for lst in [[i] * int(x) for i, x in enumerate(cell_statistics[:, j])]
                    for elem in lst
                ],
                dtype=torch.long,
                device=device,
            )
            for j in range(max_dim)
        }
        return membership

    def forward(self, batch):
        """
        输入:
            batch.x_0, batch.x_1, batch.x_2, ...
            以及 neighborhoods 对应的 sparse relation tensors

        输出:
            {rank: hidden_features}
        """
        act = get_activation(self.activation)

        nbhd_cache = self.get_nbhd_cache(batch)
        membership = self.generate_membership_vectors(batch)

        x_out_per_rank = {}

        for layer_idx in range(self.layers):
            x_out_per_route = {}

            for route_index, route in enumerate(self.routes):
                src_rank, dst_rank = route

                if src_rank == dst_rank:
                    nbhd = self.neighborhoods[route_index]
                    batch_route = self.intrarank_expand(
                        batch, src_rank, nbhd, membership
                    )
                    x_out = self.intrarank_mamba_forward(
                        batch_route, layer_idx, route_index
                    )
                    x_out_per_route[route_index] = x_out

                else:
                    nbhd = nbhd_cache[(src_rank, dst_rank)]
                    batch_route = self.interrank_expand(
                        batch, src_rank, dst_rank, nbhd, membership
                    )
                    x_out = self.interrank_mamba_forward(
                        batch_route,
                        layer_idx,
                        route_index,
                        getattr(batch, f"x_{dst_rank}").shape[0],
                    )
                    x_out_per_route[route_index] = x_out

            # aggregate outputs from different neighborhoods
            x_out_per_rank = self.aggregate_inter_nbhd(x_out_per_route, layer_idx)

            # activate and write back for next layer
            for rank in x_out_per_rank:
                update = self.rank_dropout(x_out_per_rank[rank])
                current = getattr(batch, f"x_{rank}")
                if self.residual_update and current.shape == update.shape:
                    update = self.rank_norms[layer_idx][rank](current + update)
                x_out_per_rank[rank] = act(update)
                setattr(batch, f"x_{rank}", x_out_per_rank[rank])

        # make sure all ranks appear in output
        for rank in range(self.max_rank + 1):
            if rank not in x_out_per_rank:
                x_out_per_rank[rank] = getattr(batch, f"x_{rank}")

        return x_out_per_rank


def interrank_boundary_index(x_src, boundary_index, n_dst_nodes):
    """
    将跨 rank 的 boundary / coboundary 关系转成 lifted graph。

    参数
    ----
    x_src : Tensor [n_src, C]
        源 rank 特征
    boundary_index : Tensor or list-like with shape [2, E]
        boundary_index[0] 是 dst cell id
        boundary_index[1] 是 src cell id
    n_dst_nodes : int
        目标 rank 的节点数

    返回
    ----
    edge_index : Tensor [2, E]
        lifted graph 的边
    edge_attr : Tensor [E, C] or [E, 1]
        由源 rank 特征生成的边特征
    """
    node_ids = (
        boundary_index[0]
        if torch.is_tensor(boundary_index[0])
        else torch.tensor(boundary_index[0], dtype=torch.long, device=x_src.device)
    )
    edge_ids = (
        boundary_index[1]
        if torch.is_tensor(boundary_index[1])
        else torch.tensor(boundary_index[1], dtype=torch.long, device=x_src.device)
    )

    node_ids = node_ids.to(x_src.device, dtype=torch.long)
    edge_ids = edge_ids.to(x_src.device, dtype=torch.long)

    adjusted_edge_ids = edge_ids + int(n_dst_nodes)

    forward_edges = torch.stack([adjusted_edge_ids, node_ids], dim=0)
    reverse_edges = torch.stack([node_ids, adjusted_edge_ids], dim=0)
    edge_index = torch.cat([forward_edges, reverse_edges], dim=1)

    edge_attr = x_src[edge_ids]
    if edge_attr.dim() == 1:
        edge_attr = edge_attr.unsqueeze(-1)
    edge_attr = torch.cat([edge_attr, edge_attr], dim=0)

    return edge_index, edge_attr


def get_activation(nonlinearity, return_module=False):
    """
    Activation resolver.
    """
    if nonlinearity == "relu":
        module = torch.nn.ReLU
        function = F.relu
    elif nonlinearity == "elu":
        module = torch.nn.ELU
        function = F.elu
    elif nonlinearity == "id":
        module = torch.nn.Identity

        def function(x):
            return x

    elif nonlinearity == "sigmoid":
        module = torch.nn.Sigmoid
        function = torch.sigmoid
    elif nonlinearity == "tanh":
        module = torch.nn.Tanh
        function = torch.tanh
    else:
        raise NotImplementedError(
            f"Nonlinearity {nonlinearity} is not currently supported."
        )

    if return_module:
        return module
    return function
