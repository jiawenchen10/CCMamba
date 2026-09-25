"""
构造用于过平滑/过膨胀探测的合成"瓶颈"数据集。

核心结构: path-of-cliques ("糖葫芦图" / dumbbell chain)
--------------------------------------------------------
    [clique_0] --bridge-- [clique_1] --bridge-- ... --bridge-- [clique_{K-1}]

每个 clique 内部节点两两相连（稠密，容易过平滑），相邻 clique 之间只有
**一条**桥边相连（稀疏，是经典的过膨胀瓶颈，参考 Alon & Yahav 2021 /
Topping et al. 2022 的分析范式）。这样构造出的图同时具备:
    - 局部稠密 -> 便于观察 Dirichlet energy / MAD 随深度的过平滑现象
    - 全局稀疏路径 -> 便于观察"首尾 clique 之间的敏感度"随深度/跳数的过膨胀现象

graph / hypergraph / simplicial 三种 domain 都基于**同一个** 1-skeleton
（同一批节点、同一批 clique 划分）构造，只是把 clique 的"稠密连接"用不同的
拓扑结构表达（graph: 团的全部边；hypergraph: 一条超边覆盖整个 clique；
simplicial: clique 内部填充 2-simplex）。这样三个 domain 的测试结果在
"跳数"这个维度上是可以互相比较的。
"""

from __future__ import annotations

import itertools
import random
from dataclasses import dataclass, field
from typing import List, Tuple

import torch


@dataclass
class BottleneckSkeleton:
    num_nodes: int
    clusters: List[List[int]]          # 每个 clique 的节点 id 列表
    bridge_edges: List[Tuple[int, int]]  # clique 之间的桥边 (port_i, port_{i+1})
    edge_index: torch.Tensor            # [2, E] 无向图（团内全连接 + 桥边），用于跳数计算


def make_bottleneck_skeleton(
    num_clusters: int = 6, cluster_size: int = 8, seed: int = 0
) -> BottleneckSkeleton:
    """构造 path-of-cliques 骨架。

    Parameters
    ----------
    num_clusters : int
        clique 数量 K。首尾 clique 之间的最短路径长度 = K - 1（跳数）。
    cluster_size : int
        每个 clique 的节点数。
    seed : int
        随机种子（目前只影响后续附加在骨架上的随机特征，骨架本身是确定性的）。

    Returns
    -------
    BottleneckSkeleton
    """
    random.seed(seed)
    clusters = []
    node_id = 0
    for _ in range(num_clusters):
        clusters.append(list(range(node_id, node_id + cluster_size)))
        node_id += cluster_size
    num_nodes = node_id

    edges = []
    for cl in clusters:
        for u, v in itertools.combinations(cl, 2):
            edges.append((u, v))

    bridge_edges = []
    for i in range(num_clusters - 1):
        # 用每个 clique 的最后一个节点作为“port”，与下一个 clique 的第一个节点相连
        port_a = clusters[i][-1]
        port_b = clusters[i + 1][0]
        edges.append((port_a, port_b))
        bridge_edges.append((port_a, port_b))

    src = [u for u, v in edges] + [v for u, v in edges]
    dst = [v for u, v in edges] + [u for u, v in edges]
    edge_index = torch.tensor([src, dst], dtype=torch.long)

    return BottleneckSkeleton(
        num_nodes=num_nodes,
        clusters=clusters,
        bridge_edges=bridge_edges,
        edge_index=edge_index,
    )


# --------------------------------------------------------------------------
# graph domain
# --------------------------------------------------------------------------


def make_graph_batch(skeleton: BottleneckSkeleton, in_channels: int, seed: int = 0):
    """graph domain 的输入: 直接返回骨架本身的 edge_index。

    Returns
    -------
    x : Tensor [N, in_channels]
    edge_index : LongTensor [2, E]
    """
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(skeleton.num_nodes, in_channels, generator=g)
    return x, skeleton.edge_index


# --------------------------------------------------------------------------
# hypergraph domain
# --------------------------------------------------------------------------


def make_hypergraph_batch(skeleton: BottleneckSkeleton, in_channels: int, seed: int = 0):
    """hypergraph domain 的输入。

    每个 clique 变成一条超边（覆盖该 clique 全部节点），每条桥边也单独作为一条
    超边（覆盖两个 port 节点），这样"局部稠密 / 全局稀疏瓶颈"的结构被保留。

    Returns
    -------
    x : Tensor [N, in_channels]
    incidence_edge_index : LongTensor [2, M]
        第 0 行是 node id，第 1 行是 hyperedge id，与
        ``topobench/nn/wrappers/hypergraph/hypergraph_wrapper.py`` 里
        ``batch.incidence_hyperedges`` 的语义一致（node -> hyperedge）。
    """
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(skeleton.num_nodes, in_channels, generator=g)

    node_list, hedge_list = [], []
    hedge_id = 0
    for cl in skeleton.clusters:
        for n in cl:
            node_list.append(n)
            hedge_list.append(hedge_id)
        hedge_id += 1
    for (a, b) in skeleton.bridge_edges:
        node_list.append(a)
        hedge_list.append(hedge_id)
        node_list.append(b)
        hedge_list.append(hedge_id)
        hedge_id += 1

    incidence_edge_index = torch.tensor([node_list, hedge_list], dtype=torch.long)
    return x, incidence_edge_index


# --------------------------------------------------------------------------
# simplicial domain
# --------------------------------------------------------------------------


def make_simplicial_batch(skeleton: BottleneckSkeleton, hidden_channels: int, seed: int = 0):
    """simplicial domain (rank 0/1/2) 的输入。

    每个 clique 内部按相邻三元组填充若干 2-simplex（三角形），从而在 rank-1 / rank-2
    上也复现"局部稠密"，桥边保持为孤立的 1-simplex（不落在任何三角形里），从而在
    rank-1 上也构成瓶颈。

    依赖 vendored 的 TopoNetX (``TopoNetX/toponetx``) 来计算 incidence /
    hodge laplacian，之后转换成本仓库 SCCNWrapper 风格的张量。

    Returns
    -------
    x_all : (x_0, x_1, x_2)
    laplacian_all : (L0, L1d, L1u, L2)   # 均为 torch.sparse_coo_tensor
    incidence_all : (b1, b2)             # 均为 torch.sparse_coo_tensor
    skeleton_edge_index : LongTensor [2, E]  # 供敏感度分析使用的 1-skeleton
    """
    import numpy as np
    import scipy.sparse as sp
    import sys
    import os

    # 确保能 import 到仓库自带的 TopoNetX（vendored 在 <repo_root>/TopoNetX 目录下）。
    # 本文件位于 <repo_root>/scripts/analysis/synthetic_data.py，所以要上跳两级。
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    toponetx_root = os.path.join(repo_root, "TopoNetX")
    if os.path.isdir(toponetx_root) and toponetx_root not in sys.path:
        sys.path.insert(0, toponetx_root)

    import toponetx as tnx

    simplices = []
    for cl in skeleton.clusters:
        for a, b, c in zip(cl[:-2], cl[1:-1], cl[2:]):
            simplices.append((a, b, c))
    # 保证桥边节点也在复形里（作为孤立 1-simplex）
    for (a, b) in skeleton.bridge_edges:
        simplices.append((a, b))
    # 保证所有节点都出现（有的 clique 太小生成不出三角形）
    for n in range(skeleton.num_nodes):
        simplices.append((n,))

    SC = tnx.SimplicialComplex(simplices)

    def to_torch_sparse(csr):
        csr = csr.tocoo()
        indices = torch.tensor(np.vstack([csr.row, csr.col]), dtype=torch.long)
        values = torch.tensor(csr.data, dtype=torch.float32)
        return torch.sparse_coo_tensor(indices, values, csr.shape).coalesce()

    n0 = len(SC.skeleton(0))
    n1 = len(SC.skeleton(1))
    n2 = len(SC.skeleton(2)) if SC.dim >= 2 else 0

    b1 = to_torch_sparse(SC.incidence_matrix(1))
    if n2 > 0:
        b2 = to_torch_sparse(SC.incidence_matrix(2))
    else:
        b2 = torch.sparse_coo_tensor(
            torch.empty((2, 0), dtype=torch.long), torch.empty(0), (n1, 0)
        )

    L0 = to_torch_sparse(SC.hodge_laplacian_matrix(0))
    L1d = to_torch_sparse(SC.down_laplacian_matrix(1))
    L1u = (
        to_torch_sparse(SC.up_laplacian_matrix(1))
        if n2 > 0
        else torch.sparse_coo_tensor(
            torch.empty((2, 0), dtype=torch.long), torch.empty(0), (n1, n1)
        )
    )
    L2 = (
        to_torch_sparse(SC.hodge_laplacian_matrix(2))
        if n2 > 0
        else torch.sparse_coo_tensor(
            torch.empty((2, 0), dtype=torch.long), torch.empty(0), (0, 0)
        )
    )

    g = torch.Generator().manual_seed(seed)
    x_0 = torch.randn(n0, hidden_channels, generator=g)
    x_1 = torch.randn(n1, hidden_channels, generator=g)
    x_2 = torch.randn(max(n2, 0), hidden_channels, generator=g) if n2 > 0 else torch.zeros(0, hidden_channels)

    return (
        (x_0, x_1, x_2),
        (L0, L1d, L1u, L2),
        (b1, b2),
        skeleton.edge_index,
    )
