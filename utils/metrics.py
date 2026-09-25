"""
过平滑 (over-smoothing) / 过膨胀 (over-squashing) 量化指标。

设计目标
--------
与具体 domain (graph / hypergraph / simplicial / cell / combinatorial) 无关，
只依赖:
    1. 某一层输出的节点/cell 表征矩阵 h : Tensor [N, D]
    2. 一个描述"谁和谁相邻"的无向图骨架 edge_index : LongTensor [2, E]
       (对 hypergraph 用 clique-expansion 或者原始 1-skeleton 都可以，
        只要保证跨 domain 用的是同一个骨架，指标才可比。)

提供三类指标:
    * Dirichlet energy  -> 过平滑（层间/深度维度）
    * MAD (Mean Average Distance) -> 过平滑，作为 Dirichlet energy 的交叉验证
    * sensitivity-by-hop-distance (Jacobian 敏感度) -> 过膨胀（距离维度）

用法参考 scripts/analysis/run_depth_probe_*.py。
"""

from __future__ import annotations

import math
from collections import deque, defaultdict
from typing import Dict, List, Optional, Sequence

import torch


# --------------------------------------------------------------------------
# 图骨架工具
# --------------------------------------------------------------------------


def bfs_hop_distances(
    edge_index: torch.Tensor, num_nodes: int, source: int
) -> torch.Tensor:
    """从 `source` 出发做 BFS，返回每个节点到 source 的最短跳数。

    不可达的节点距离记为 -1。

    Parameters
    ----------
    edge_index : LongTensor [2, E]
        无向图的边列表（如果原本是有向的，请自行对称化）。
    num_nodes : int
        节点总数。
    source : int
        起点节点 id。

    Returns
    -------
    LongTensor [num_nodes]
    """
    adj: List[List[int]] = [[] for _ in range(num_nodes)]
    src, dst = edge_index[0].tolist(), edge_index[1].tolist()
    for u, v in zip(src, dst):
        adj[u].append(v)
        adj[v].append(u)

    dist = [-1] * num_nodes
    dist[source] = 0
    q = deque([source])
    while q:
        u = q.popleft()
        for v in adj[u]:
            if dist[v] == -1:
                dist[v] = dist[u] + 1
                q.append(v)

    return torch.tensor(dist, dtype=torch.long)


# --------------------------------------------------------------------------
# 过平滑指标
# --------------------------------------------------------------------------


def dirichlet_energy(h: torch.Tensor, edge_index: torch.Tensor) -> float:
    """计算表征矩阵 h 相对于图骨架 edge_index 的 Dirichlet energy。

        E(h) = (1 / |E|) * sum_{(i,j) in E} || h_i - h_j ||_2^2

    该值随层数增加而单调趋近 0，是过平滑最直接的信号。

    Parameters
    ----------
    h : Tensor [N, D]
    edge_index : LongTensor [2, E]

    Returns
    -------
    float
    """
    if edge_index.numel() == 0:
        return float("nan")
    row, col = edge_index
    diff = h[row] - h[col]
    energy = diff.pow(2).sum(dim=-1).mean()
    return float(energy.detach().cpu().item())


def mad_metric(h: torch.Tensor, max_pairs: int = 200_000) -> float:
    """Mean Average Distance：节点两两余弦距离的均值 (Chen et al., 2020)。

    值越接近 0，说明所有表征越"糊成一团"（过平滑越严重）。
    对大规模 N，会随机采样节点对以控制开销。

    Parameters
    ----------
    h : Tensor [N, D]
    max_pairs : int
        当 N*(N-1)/2 超过该值时，改为随机采样这么多个 pair 做近似估计。

    Returns
    -------
    float
    """
    h = h.detach()
    n = h.size(0)
    if n < 2:
        return float("nan")

    h_norm = torch.nn.functional.normalize(h, p=2, dim=-1, eps=1e-8)
    total_pairs = n * (n - 1) // 2

    if total_pairs <= max_pairs:
        sim = h_norm @ h_norm.t()  # [N, N]
        iu = torch.triu_indices(n, n, offset=1)
        cos_sim = sim[iu[0], iu[1]]
    else:
        idx_i = torch.randint(0, n, (max_pairs,))
        idx_j = torch.randint(0, n, (max_pairs,))
        mask = idx_i != idx_j
        idx_i, idx_j = idx_i[mask], idx_j[mask]
        cos_sim = (h_norm[idx_i] * h_norm[idx_j]).sum(dim=-1)

    cos_dist = 1.0 - cos_sim
    return float(cos_dist.mean().cpu().item())


# --------------------------------------------------------------------------
# 过膨胀指标：基于 Jacobian 敏感度随跳数衰减
# --------------------------------------------------------------------------


def sensitivity_by_distance(
    output_scalar: torch.Tensor,
    x: torch.Tensor,
    hop_dist: torch.Tensor,
    max_distance: Optional[int] = None,
) -> Dict[int, float]:
    """基于一次反向传播，统计"目标节点的输出"对"各跳数节点输入"的敏感度。

    做法 (参考 Topping et al. 2022 / Xu et al. 2018 的 influence/sensitivity 框架):
        1. 调用方需要构造一个标量 output_scalar = f(model(x))_target ，
           通常取 ``model_output[target_node].abs().sum()``。
        2. 对 x (要求 requires_grad_(True)) 反传一次，得到 grad_x : [N, D_in]。
        3. 每个节点 i 的敏感度定义为 ||grad_x[i]||_2 。
        4. 按 hop_dist 分桶求均值，得到 "敏感度 vs. 跳数" 曲线。

    如果模型没有过膨胀问题，敏感度应当随跳数衰减得较慢（远处节点依然能提供
    非零梯度）；如果模型过膨胀严重，敏感度会随跳数指数级衰减到数值零，
    即使增加深度也无法恢复远处节点的影响力。

    Parameters
    ----------
    output_scalar : Tensor (0-dim)
        用于反传的标量输出，必须是 x 的可微函数。
    x : Tensor [N, D_in]
        模型输入，要求 ``x.requires_grad`` 为 True 且在构建 output_scalar 之前设置。
    hop_dist : LongTensor [N]
        每个节点到目标节点的跳数（-1 表示不可达，将被忽略）。
    max_distance : int, optional
        只统计到这个跳数为止；默认统计全部可达节点。

    Returns
    -------
    dict[int, float]
        {hop_distance: mean_sensitivity}
    """
    if x.grad is not None:
        x.grad = None

    grads = torch.autograd.grad(
        output_scalar, x, retain_graph=True, create_graph=False, allow_unused=True
    )[0]

    if grads is None:
        # 说明 output_scalar 与 x 之间没有可微路径（比如某一层把梯度截断了）。
        # 返回全 0，调用方据此就能看出"信息完全传不过去"。
        grads = torch.zeros_like(x)

    node_sensitivity = grads.detach().norm(dim=-1)  # [N]

    result: Dict[int, float] = {}
    max_d = int(hop_dist.max().item()) if max_distance is None else max_distance
    for d in range(0, max_d + 1):
        mask = hop_dist == d
        if mask.any():
            result[d] = float(node_sensitivity[mask].mean().item())
    return result


# --------------------------------------------------------------------------
# 汇总 / 落盘
# --------------------------------------------------------------------------


class DepthProbeResult:
    """收集单个 depth 的所有指标，便于后续统一导出。"""

    def __init__(self, depth: int):
        self.depth = depth
        self.layer_energy: List[float] = []
        self.layer_mad: List[float] = []
        self.sensitivity: Dict[int, float] = {}

    def as_row(self) -> dict:
        return {
            "depth": self.depth,
            "final_dirichlet_energy": self.layer_energy[-1] if self.layer_energy else math.nan,
            "final_mad": self.layer_mad[-1] if self.layer_mad else math.nan,
            "layer_energy_curve": self.layer_energy,
            "layer_mad_curve": self.layer_mad,
            "sensitivity_by_distance": self.sensitivity,
        }


def save_results_csv(results: Sequence[DepthProbeResult], path: str) -> None:
    import csv

    max_hop = 0
    for r in results:
        if r.sensitivity:
            max_hop = max(max_hop, max(r.sensitivity.keys()))

    fieldnames = ["depth", "final_dirichlet_energy", "final_mad"] + [
        f"sensitivity_hop_{d}" for d in range(max_hop + 1)
    ]

    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in results:
            row = {
                "depth": r.depth,
                "final_dirichlet_energy": r.layer_energy[-1] if r.layer_energy else "",
                "final_mad": r.layer_mad[-1] if r.layer_mad else "",
            }
            for d in range(max_hop + 1):
                row[f"sensitivity_hop_{d}"] = r.sensitivity.get(d, "")
            writer.writerow(row)


def plot_results(results: Sequence[DepthProbeResult], title: str, out_png: str) -> None:
    """画两张子图: (1) energy/MAD 随深度衰减, (2) 敏感度随跳数衰减(不同深度多条线)。"""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))

    depths = [r.depth for r in results]
    energies = [r.layer_energy[-1] if r.layer_energy else math.nan for r in results]
    mads = [r.layer_mad[-1] if r.layer_mad else math.nan for r in results]

    axes[0].plot(depths, energies, marker="o")
    axes[0].set_xlabel("depth (n_layers)")
    axes[0].set_ylabel("Dirichlet energy (final layer)")
    axes[0].set_title("over-smoothing: energy vs depth")
    axes[0].set_yscale("log")

    axes[1].plot(depths, mads, marker="o", color="tab:orange")
    axes[1].set_xlabel("depth (n_layers)")
    axes[1].set_ylabel("MAD (final layer)")
    axes[1].set_title("over-smoothing: MAD vs depth")

    for r in results:
        if not r.sensitivity:
            continue
        xs = sorted(r.sensitivity.keys())
        ys = [r.sensitivity[d] for d in xs]
        axes[2].plot(xs, ys, marker="o", label=f"depth={r.depth}")
    axes[2].set_xlabel("hop distance from target cell")
    axes[2].set_ylabel("mean |d output / d input|")
    axes[2].set_title("over-squashing: sensitivity vs hop distance")
    axes[2].set_yscale("log")
    axes[2].legend(fontsize=8)

    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
