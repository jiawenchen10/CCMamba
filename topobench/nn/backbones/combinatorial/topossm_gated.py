"""
TopoTuneMamba 的跨阶(cross-rank)聚合消融变体。

背景 (对应论文讨论里"跨阶聚合方式消融"这条实验):
    原始 TopoTuneMamba.aggregate_inter_nbhd() 把所有指向同一个目标 rank 的
    route 输出直接相加 (无归一化、无门控)。这正是 Alon & Yahav 意义上经典的
    "over-squashing" 成因: 无论有多少条 route 汇入同一个 rank，最终都被压进
    一个定长向量里简单求和，选择性 SSM 在序列内部避免的瓶颈，在这一步又被
    重新引入。

    这个文件提供一个最小改动的对照组: 每个 (layer, dst_rank) 学习一组可训练
    的 softmax 门控权重，对汇入同一 rank 的多条 route 做加权融合，而不是等权
    求和。用来验证"跨阶聚合的求和瓶颈"这个诊断是否真的能通过一个简单的门控
    修复来缓解。

用法: 复制一份 configs/model/combinatorial/topossm.yaml 改成
    backbone._target_: topobench.nn.backbones.combinatorial.topossm_gated.TopoTuneMambaGated
其余参数不变即可，见同目录下 topossm_gated.yaml。
"""

import torch

from topobench.nn.backbones.combinatorial.topossm import (
    TopoTuneMamba,
    get_activation,
)


class TopoTuneMambaGated(TopoTuneMamba):
    """TopoTuneMamba 变体：跨阶聚合从等权求和换成可学习的 softmax 门控加权。"""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        # 统计每个 dst_rank 有多少条 route 汇入，给每个 (layer, dst_rank) 建一个
        # 可训练的门控向量（未归一化的 logits，forward 时做 softmax）。
        dst_rank_route_indices = {}
        for route_index, (_, dst_rank) in enumerate(self.routes):
            dst_rank_route_indices.setdefault(dst_rank, []).append(route_index)
        self._dst_rank_route_indices = dst_rank_route_indices

        self.route_gates = torch.nn.ParameterDict()
        for layer_idx in range(self.layers):
            for dst_rank, route_indices in dst_rank_route_indices.items():
                if len(route_indices) <= 1:
                    continue  # 只有一条 route 时无需门控
                key = f"layer{layer_idx}_rank{dst_rank}"
                self.route_gates[key] = torch.nn.Parameter(
                    torch.zeros(len(route_indices))
                )

    def aggregate_inter_nbhd_gated(self, x_out_per_route, layer_idx):
        """用 softmax 门控加权代替等权求和，聚合汇入同一 dst_rank 的 route 输出。"""
        x_out_per_rank = {}
        for dst_rank, route_indices in self._dst_rank_route_indices.items():
            key = f"layer{layer_idx}_rank{dst_rank}"
            if len(route_indices) <= 1:
                # 只有一条 route，直接透传
                x_out_per_rank[dst_rank] = x_out_per_route[route_indices[0]]
                continue

            gate_logits = self.route_gates[key]
            weights = torch.softmax(gate_logits, dim=0)  # [num_routes_into_this_rank]

            acc = None
            for w, route_index in zip(weights, route_indices):
                term = w * x_out_per_route[route_index]
                acc = term if acc is None else acc + term
            x_out_per_rank[dst_rank] = acc
        return x_out_per_rank

    def forward(self, batch):
        """和基类 forward 完全一致，只是把 aggregate_inter_nbhd 换成门控版本。"""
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

            # 唯一区别: 门控加权聚合，而不是基类里的等权求和
            x_out_per_rank = self.aggregate_inter_nbhd_gated(x_out_per_route, layer_idx)

            for rank in x_out_per_rank:
                x_out_per_rank[rank] = act(x_out_per_rank[rank])
                setattr(batch, f"x_{rank}", x_out_per_rank[rank])

        for rank in range(self.max_rank + 1):
            if rank not in x_out_per_rank:
                x_out_per_rank[rank] = getattr(batch, f"x_{rank}")

        return x_out_per_rank
