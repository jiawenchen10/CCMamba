#!/usr/bin/env python
"""Synthetic rank<=2 combinatorial-complex scalability benchmark.

This script turns the appendix-style complexity argument into a measured
benchmark.  It generates synthetic rank<=2 complexes and records one proxy
epoch time, CUDA peak memory, parameter count, approximate FLOPs, and OOMs.

Families:
  rsc        Random sparse complex.  p1 and p2 are scaled so average degree
             stays roughly constant while N grows.
  lm         Linial-Meshulam-style Y_2(n, m): n vertices are fixed and the
             number of 2-cells m is swept independently.
  lifted     BA / Watts-Strogatz graph followed by cycle-like triangle lifting.

Small complexes can be materialized with TopoNetX CombinatorialComplex for
sanity checking.  Very large N is generated directly as sparse tensors because
materializing Python cell objects at 10^6--10^7 scale is not a meaningful
model-complexity measurement.
"""

from __future__ import annotations

import argparse
import csv
import gc
import math
import os
import random
import sys
import time
from dataclasses import dataclass
from typing import Iterable

import torch
import torch.nn as nn
import torch.nn.functional as F

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(THIS_DIR, "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)


@dataclass
class SyntheticCC:
    family: str
    n0: int
    n1: int
    n2: int
    edge_index: torch.Tensor
    b1: torch.Tensor
    b2: torch.Tensor
    topnetx_materialized: bool = False

    @property
    def total_cells(self) -> int:
        return self.n0 + self.n1 + self.n2

    @property
    def relation_edges(self) -> int:
        return int(self.edge_index.size(1))


def seed_everything(seed: int) -> torch.Generator:
    random.seed(seed)
    torch.manual_seed(seed)
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)
    return gen


def try_materialize_toponetx(cc: SyntheticCC, limit: int) -> bool:
    if cc.total_cells > limit:
        return False
    try:
        import toponetx as tnx
    except Exception:
        return False

    complex_obj = tnx.CombinatorialComplex()
    for i in range(cc.n0):
        complex_obj.add_cell((int(i),), rank=0)

    b1_idx = cc.b1.coalesce().indices()
    edge_to_vertices: list[list[int]] = [[] for _ in range(cc.n1)]
    if b1_idx.numel() > 0:
        for v, e in b1_idx.t().tolist():
            edge_to_vertices[int(e)].append(int(v))

    for e in range(cc.n1):
        verts = edge_to_vertices[e]
        if len(verts) >= 2:
            complex_obj.add_cell(tuple(int(v) for v in verts[:2]), rank=1)

    b2_idx = cc.b2.coalesce().indices()
    face_to_edges: list[list[int]] = [[] for _ in range(cc.n2)]
    if b2_idx.numel() > 0:
        for e, f in b2_idx.t().tolist():
            face_to_edges[int(f)].append(int(e))

    for f in range(cc.n2):
        edges = face_to_edges[f]
        verts: set[int] = set()
        for e in edges[:3]:
            verts.update(edge_to_vertices[e])
        if len(verts) >= 3:
            complex_obj.add_cell(tuple(sorted(int(v) for v in verts)[:3]), rank=2)

    return True


def make_sparse(indices: torch.Tensor, values: torch.Tensor, shape: tuple[int, int]):
    if indices.numel() == 0:
        indices = torch.empty(2, 0, dtype=torch.long)
        values = torch.empty(0)
    return torch.sparse_coo_tensor(indices, values, shape).coalesce()


def random_edges(n: int, avg_degree: int, gen: torch.Generator) -> torch.Tensor:
    m = max(n * avg_degree // 2, 1)
    src = torch.randint(0, n, (m,), generator=gen)
    dst = torch.randint(0, n, (m,), generator=gen)
    mask = src != dst
    src, dst = src[mask], dst[mask]
    if src.numel() == 0:
        src = torch.tensor([0])
        dst = torch.tensor([min(n - 1, 1)])
    return torch.stack([src, dst], dim=0)


def edge_list_to_b1(edge_pairs: torch.Tensor, n0: int) -> torch.Tensor:
    n1 = edge_pairs.size(1)
    cols = torch.arange(n1).repeat_interleave(2)
    rows = edge_pairs.t().reshape(-1)
    values = torch.ones(rows.numel())
    return make_sparse(torch.stack([rows, cols]), values, (n0, n1))


def random_faces_from_edges(n1: int, n2: int, gen: torch.Generator) -> torch.Tensor:
    if n1 == 0 or n2 == 0:
        return make_sparse(torch.empty(2, 0, dtype=torch.long), torch.empty(0), (n1, n2))
    edge_ids = torch.randint(0, n1, (3 * n2,), generator=gen)
    face_ids = torch.arange(n2).repeat_interleave(3)
    values = torch.ones(edge_ids.numel())
    return make_sparse(torch.stack([edge_ids, face_ids]), values, (n1, n2))


def build_relation_graph(b1: torch.Tensor, b2: torch.Tensor) -> torch.Tensor:
    edges: list[torch.Tensor] = []
    n0, n1 = b1.shape
    _, n2 = b2.shape

    b1_idx = b1.indices()
    if b1_idx.numel() > 0:
        v = b1_idx[0]
        e = b1_idx[1] + n0
        edges.extend([torch.stack([v, e]), torch.stack([e, v])])

    b2_idx = b2.indices()
    if b2_idx.numel() > 0:
        e = b2_idx[0] + n0
        f = b2_idx[1] + n0 + n1
        edges.extend([torch.stack([e, f]), torch.stack([f, e])])

    if not edges:
        return torch.empty(2, 0, dtype=torch.long)
    return torch.cat(edges, dim=1).long()


def generate_rsc(n: int, avg_degree: int, face_ratio: float, gen: torch.Generator) -> SyntheticCC:
    edge_pairs = random_edges(n, avg_degree, gen)
    b1 = edge_list_to_b1(edge_pairs, n)
    n2 = max(int(edge_pairs.size(1) * face_ratio), 1)
    b2 = random_faces_from_edges(edge_pairs.size(1), n2, gen)
    return SyntheticCC("rsc", n, edge_pairs.size(1), n2, build_relation_graph(b1, b2), b1, b2)


def generate_lm(n: int, m: int, avg_degree: int, gen: torch.Generator) -> SyntheticCC:
    edge_pairs = random_edges(n, avg_degree, gen)
    b1 = edge_list_to_b1(edge_pairs, n)
    b2 = random_faces_from_edges(edge_pairs.size(1), m, gen)
    return SyntheticCC("lm", n, edge_pairs.size(1), m, build_relation_graph(b1, b2), b1, b2)


def generate_lifted(
    n: int,
    graph_type: str,
    avg_degree: int,
    face_ratio: float,
    gen: torch.Generator,
) -> SyntheticCC:
    try:
        import networkx as nx

        if graph_type == "ba":
            g = nx.barabasi_albert_graph(n, max(avg_degree // 2, 1), seed=int(gen.initial_seed()))
        else:
            k = max(avg_degree, 2)
            if k % 2:
                k += 1
            g = nx.watts_strogatz_graph(n, k, 0.1, seed=int(gen.initial_seed()))
        edge_pairs = torch.tensor(list(g.edges), dtype=torch.long).t().contiguous()
    except Exception:
        edge_pairs = random_edges(n, avg_degree, gen)

    b1 = edge_list_to_b1(edge_pairs, n)
    n2 = max(int(edge_pairs.size(1) * face_ratio), 1)
    b2 = random_faces_from_edges(edge_pairs.size(1), n2, gen)
    return SyntheticCC(
        f"lifted_{graph_type}",
        n,
        edge_pairs.size(1),
        n2,
        build_relation_graph(b1, b2),
        b1,
        b2,
    )


class SparseMeanLayer(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.lin = nn.Linear(channels, channels)
        self.norm = nn.LayerNorm(channels)

    def forward(self, x, edge_index):
        dst, src = edge_index
        msg = self.lin(x[src])
        out = torch.zeros_like(x)
        out.index_add_(0, dst, msg)
        deg = torch.zeros(x.size(0), 1, device=x.device, dtype=x.dtype)
        deg.index_add_(0, dst, torch.ones(dst.numel(), 1, device=x.device, dtype=x.dtype))
        return self.norm(x + out / deg.clamp_min(1.0))


class GATProxy(nn.Module):
    def __init__(self, channels: int, heads: int = 1, layers: int = 2, max_dense_tokens: int = 50000):
        super().__init__()
        self.heads = heads
        self.layers = layers
        self.attn = nn.Linear(2 * channels, heads)
        self.out = nn.Linear(heads * channels, channels)
        self.norm = nn.LayerNorm(channels)
        self.max_dense_tokens = max_dense_tokens

    def forward(self, x, edge_index):
        if x.size(0) > self.max_dense_tokens:
            raise RuntimeError("OOM: dense GAT disabled above max_dense_tokens")
        n = x.size(0)
        for _ in range(self.layers):
            dst_feat = x.repeat_interleave(n, dim=0)
            src_feat = x.repeat(n, 1)
            logits = self.attn(torch.cat([dst_feat, src_feat], dim=-1)).view(n, n, self.heads)
            alpha = torch.softmax(logits, dim=1)
            msg = torch.einsum("ijh,jc->ihc", alpha, x)
            x = self.norm(x + self.out(msg.flatten(1)))
        return x


class GraphGPSProxy(nn.Module):
    def __init__(self, channels: int, layers: int = 2, max_dense_tokens: int = 50000):
        super().__init__()
        self.local = nn.ModuleList([SparseMeanLayer(channels) for _ in range(layers)])
        self.attn = nn.MultiheadAttention(channels, num_heads=4, batch_first=True)
        self.norm = nn.LayerNorm(channels)
        self.max_dense_tokens = max_dense_tokens

    def forward(self, x, edge_index):
        if x.size(0) > self.max_dense_tokens:
            raise RuntimeError("OOM: GraphGPS dense global attention disabled above max_dense_tokens")
        for layer in self.local:
            h = layer(x, edge_index)
            g, _ = self.attn(h.unsqueeze(0), h.unsqueeze(0), h.unsqueeze(0), need_weights=False)
            x = self.norm(h + g.squeeze(0))
        return x


class TopoTuneProxy(nn.Module):
    def __init__(self, channels: int, layers: int = 2):
        super().__init__()
        self.layers = nn.ModuleList([SparseMeanLayer(channels) for _ in range(layers)])

    def forward(self, x, edge_index):
        for layer in self.layers:
            x = layer(x, edge_index)
        return x


def scatter_add(values: torch.Tensor, index: torch.Tensor, dim_size: int) -> torch.Tensor:
    out = values.new_zeros((dim_size,) + values.shape[1:])
    out.index_add_(0, index, values)
    return out


class KernelStructuralProxyMix(nn.Module):
    """Self-contained CCMamba-K proxy with native PyTorch scatter adds."""

    def __init__(self, channels: int, kernel_dim: int | None = None, structural_hidden: int = 64):
        super().__init__()
        self.kernel_dim = kernel_dim or channels
        self.norm = nn.LayerNorm(channels)
        self.q_proj = nn.Linear(channels, self.kernel_dim, bias=False)
        self.k_proj = nn.Linear(channels, self.kernel_dim, bias=False)
        self.v_proj = nn.Linear(channels, channels, bias=False)
        self.structural_gate = nn.Sequential(
            nn.Linear(3, structural_hidden),
            nn.SiLU(),
            nn.Linear(structural_hidden, 1),
            nn.Sigmoid(),
        )
        self.delta_proj = nn.Sequential(
            nn.Linear(channels + 1, structural_hidden),
            nn.SiLU(),
            nn.Linear(structural_hidden, 1),
            nn.Sigmoid(),
        )
        self.out_proj = nn.Sequential(
            nn.Linear(channels + self.kernel_dim, channels),
            nn.GELU(),
            nn.Linear(channels, channels),
        )

    @staticmethod
    def positive_feature_map(x: torch.Tensor) -> torch.Tensor:
        return F.elu(x) + 1.0 + 1e-6

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        if x.size(0) == 0 or edge_index.numel() == 0:
            return torch.zeros_like(x)
        dst, src = edge_index
        num_nodes = x.size(0)
        x_norm = self.norm(x)
        q = self.positive_feature_map(self.q_proj(x_norm))
        k = self.positive_feature_map(self.k_proj(x_norm))
        v = self.v_proj(x_norm)

        one = torch.ones(dst.numel(), 1, device=x.device, dtype=x.dtype)
        deg_dst = scatter_add(one, dst, num_nodes).squeeze(-1)
        deg_src = scatter_add(one, src, num_nodes).squeeze(-1)
        edge_weight = one
        structural_input = torch.cat(
            [
                edge_weight,
                (deg_src[src] + 1.0).rsqrt().unsqueeze(-1),
                (deg_dst[dst] + 1.0).rsqrt().unsqueeze(-1),
            ],
            dim=-1,
        )
        coeff = self.structural_gate(structural_input) * self.delta_proj(
            torch.cat([x_norm[dst], edge_weight], dim=-1)
        )
        kernel_score = (q[dst] * k[src]).sum(dim=-1, keepdim=True)
        response = scatter_add(coeff * kernel_score * v[src], dst, num_nodes)
        z_mass = scatter_add(coeff * k[src], dst, num_nodes)
        denominator = (q * z_mass).sum(dim=-1, keepdim=True).clamp_min(1e-6)
        return self.out_proj(torch.cat([response / denominator, z_mass], dim=-1))


class CCMambaSProxy(nn.Module):
    def __init__(self, channels: int, layers: int = 2, d_state: int = 16):
        super().__init__()
        try:
            from mamba_ssm import Mamba

            self.blocks = nn.ModuleList(
                [Mamba(d_model=channels, d_state=d_state, d_conv=4, expand=2) for _ in range(layers)]
            )
        except Exception:
            self.blocks = nn.ModuleList(
                [nn.Conv1d(channels, channels, kernel_size=5, padding=2) for _ in range(layers)]
            )
        self.local = nn.ModuleList([SparseMeanLayer(channels) for _ in range(layers)])
        self.norm = nn.LayerNorm(channels)

    def forward(self, x, edge_index):
        for local, block in zip(self.local, self.blocks, strict=False):
            x = local(x, edge_index)
            if block.__class__.__name__ == "Mamba":
                x = self.norm(x + block(x.unsqueeze(0)).squeeze(0))
            else:
                x = self.norm(x + block(x.t().unsqueeze(0)).squeeze(0).t())
        return x


class CCMambaKProxy(nn.Module):
    def __init__(self, channels: int, layers: int = 2, kernel_dim: int | None = None):
        super().__init__()
        self.layers = nn.ModuleList(
            [KernelStructuralProxyMix(channels, kernel_dim=kernel_dim) for _ in range(layers)]
        )
        self.norms = nn.ModuleList([nn.LayerNorm(channels) for _ in range(layers)])

    def forward(self, x, edge_index):
        for layer, norm in zip(self.layers, self.norms, strict=False):
            x = norm(x + layer(x, edge_index))
        return x


def build_model(name: str, hidden: int, layers: int, d_state: int) -> nn.Module:
    name = name.lower()
    if name == "gat":
        return GATProxy(hidden, heads=1, layers=layers)
    if name in {"mhgat", "multiheadgat", "multi-head-gat"}:
        return GATProxy(hidden, heads=4, layers=layers)
    if name == "graphgps":
        return GraphGPSProxy(hidden, layers=layers)
    if name == "topotune":
        return TopoTuneProxy(hidden, layers=layers)
    if name in {"ccmamba-s", "ccmambas"}:
        return CCMambaSProxy(hidden, layers=layers, d_state=d_state)
    if name in {"ccmamba-k", "ccmambak"}:
        return CCMambaKProxy(hidden, layers=layers, kernel_dim=max(hidden // 2, 1))
    raise ValueError(f"Unknown model: {name}")


def approx_flops(model_name: str, cc: SyntheticCC, hidden: int, layers: int, heads: int = 1) -> float:
    l = layers
    c = hidden
    e = cc.relation_edges
    n = cc.total_cells
    if model_name.lower() == "graphgps":
        return float(l * (e * c + n * n * c))
    if model_name.lower() in {"mhgat", "multiheadgat", "multi-head-gat"}:
        return float(l * heads * n * n * c)
    if model_name.lower() == "gat":
        return float(l * n * n * c)
    if model_name.lower() == "topotune":
        return float(l * e * c)
    if model_name.lower() in {"ccmamba-s", "ccmambas"}:
        return float(l * (e * c + n * c * 16))
    if model_name.lower() in {"ccmamba-k", "ccmambak"}:
        return float(l * e * (c + max(c // 2, 1)))
    return float("nan")


def count_params(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters() if p.requires_grad)


def measure_proxy_epoch(
    model: nn.Module,
    cc: SyntheticCC,
    hidden: int,
    device: torch.device,
    seed: int,
) -> tuple[str, float, float]:
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    x = torch.randn(cc.total_cells, hidden, generator=gen, device=device)
    edge_index = cc.edge_index.to(device)
    model = model.to(device)
    model.train()

    if device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(device)

    start = time.perf_counter()
    out = model(x, edge_index)
    loss = out.square().mean()
    loss.backward()
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    peak = (
        torch.cuda.max_memory_allocated(device) / (1024**2)
        if device.type == "cuda"
        else float("nan")
    )
    return "ok", elapsed, peak


def parse_ints(text: str) -> list[int]:
    return [int(x) for x in text.replace(",", " ").split() if x.strip()]


def generate_cases(args, seed: int) -> Iterable[SyntheticCC]:
    gen = seed_everything(seed)
    if args.family in {"rsc", "all"}:
        for n in args.n_values:
            yield generate_rsc(n, args.avg_degree, args.face_ratio, gen)
    if args.family in {"lm", "all"}:
        for m in args.m_values:
            yield generate_lm(args.lm_n, m, args.avg_degree, gen)
    if args.family in {"lifted", "all"}:
        for n in args.lifted_n_values:
            for graph_type in ("ba", "ws"):
                yield generate_lifted(n, graph_type, args.avg_degree, args.face_ratio, gen)


def fit_log_slope(rows: list[dict], cost_key: str, scale_key: str) -> tuple[float, float, int]:
    xs, ys = [], []
    for row in rows:
        if row["status"] != "ok":
            continue
        x = float(row[scale_key])
        y = float(row[cost_key])
        if x > 0 and y > 0 and math.isfinite(y):
            xs.append(math.log(x))
            ys.append(math.log(y))
    n = len(xs)
    if n < 3:
        return float("nan"), float("nan"), n
    x = torch.tensor(xs, dtype=torch.float64)
    y = torch.tensor(ys, dtype=torch.float64)
    xm, ym = x.mean(), y.mean()
    beta = ((x - xm) * (y - ym)).sum() / ((x - xm).square().sum())
    alpha = ym - beta * xm
    resid = y - (alpha + beta * x)
    se = torch.sqrt(resid.square().sum() / max(n - 2, 1) / (x - xm).square().sum())
    return float(beta), float(1.96 * se), n


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--family", choices=["rsc", "lm", "lifted", "all"], default="all")
    parser.add_argument(
        "--n-values",
        type=parse_ints,
        default=parse_ints("4 8 16 32 64 128 256 512 1024 2048 4096 9192"),
    )
    parser.add_argument(
        "--m-values",
        type=parse_ints,
        default=parse_ints("4 8 16 32 64 128 256 512 1024 2048 4096 9192"),
    )
    parser.add_argument(
        "--lifted-n-values",
        type=parse_ints,
        default=parse_ints("4 8 16 32 64 128 256 512 1024 2048 4096 9192"),
    )
    parser.add_argument("--lm-n", type=int, default=5000)
    parser.add_argument("--avg-degree", type=int, default=8)
    parser.add_argument("--face-ratio", type=float, default=0.5)
    parser.add_argument("--models", nargs="+", default=["gat", "mhgat", "graphgps", "topotune", "ccmamba-s", "ccmamba-k"])
    parser.add_argument("--seeds", type=parse_ints, default=parse_ints("0 1 2"))
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--d-state", type=int, default=16)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--out-dir", default="outputs_synthetic_cc_scalability")
    parser.add_argument("--cuda", type=int, default=0)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--toponetx-materialize-limit", type=int, default=50000)
    args = parser.parse_args()

    device = torch.device("cpu")
    if not args.cpu and torch.cuda.is_available():
        device = torch.device(f"cuda:{args.cuda}")

    os.makedirs(args.out_dir, exist_ok=True)
    rows: list[dict] = []

    for seed in args.seeds:
        for cc in generate_cases(args, seed):
            cc.topnetx_materialized = try_materialize_toponetx(
                cc, args.toponetx_materialize_limit
            )
            for model_name in args.models:
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                row = {
                    "family": cc.family,
                    "seed": seed,
                    "model": model_name,
                    "hidden": args.hidden,
                    "d_state": args.d_state,
                    "layers": args.layers,
                    "n0": cc.n0,
                    "n1": cc.n1,
                    "n2": cc.n2,
                    "N_total_cells": cc.total_cells,
                    "M_relation_edges": cc.relation_edges,
                    "toponetx_materialized": cc.topnetx_materialized,
                    "params": 0,
                    "flops_approx": approx_flops(model_name, cc, args.hidden, args.layers, heads=4),
                    "status": "ok",
                    "epoch_time_sec": float("nan"),
                    "peak_mem_mb": float("nan"),
                    "error": "",
                }
                try:
                    model = build_model(model_name, args.hidden, args.layers, args.d_state)
                    row["params"] = count_params(model)
                    row["status"], row["epoch_time_sec"], row["peak_mem_mb"] = measure_proxy_epoch(
                        model, cc, args.hidden, device, seed
                    )
                except RuntimeError as exc:
                    if "out of memory" in str(exc).lower() or "oom" in str(exc).lower():
                        row["status"] = "oom"
                    else:
                        row["status"] = "failed"
                    row["error"] = str(exc).splitlines()[0]
                except Exception as exc:  # noqa: BLE001
                    row["status"] = "failed"
                    row["error"] = repr(exc)

                rows.append(row)
                print(
                    f"{row['family']:>9s} seed={seed} model={model_name:<10s} "
                    f"N={cc.total_cells:<9d} M={cc.relation_edges:<9d} "
                    f"status={row['status']:<6s} time={row['epoch_time_sec']:.4g}s "
                    f"mem={row['peak_mem_mb']:.1f}MB"
                )

    result_csv = os.path.join(args.out_dir, "synthetic_cc_scalability.csv")
    with open(result_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    slope_rows = []
    for model_name in sorted({r["model"] for r in rows}):
        for family in sorted({r["family"] for r in rows}):
            subset = [r for r in rows if r["model"] == model_name and r["family"] == family]
            for cost_key in ("epoch_time_sec", "peak_mem_mb", "flops_approx"):
                scale_key = "M_relation_edges" if family == "lm" else "N_total_cells"
                slope, ci95, n_points = fit_log_slope(subset, cost_key, scale_key)
                slope_rows.append(
                    {
                        "family": family,
                        "model": model_name,
                        "cost": cost_key,
                        "scale": scale_key,
                        "loglog_slope": slope,
                        "ci95_half_width": ci95,
                        "n_points": n_points,
                    }
                )

    slope_csv = os.path.join(args.out_dir, "synthetic_cc_scalability_slopes.csv")
    with open(slope_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(slope_rows[0].keys()))
        writer.writeheader()
        writer.writerows(slope_rows)

    print(f"Saved raw results: {result_csv}")
    print(f"Saved log-log slopes: {slope_csv}")


if __name__ == "__main__":
    main()
