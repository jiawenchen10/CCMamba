#!/usr/bin/env python
"""
实验 9: 效率 / 可扩展性对比 —— CCMamba (线性复杂度) vs self-attention (二次复杂度)

对应讨论里"效率与可扩展性"这条实验，风险低、见效快，建议优先做。用一个
简单的 self-attention 层作为"高阶 attention 基线"的代理（CAN / SAN /
topological transformer 的核心瓶颈都是 O(L^2) 的 attention），
和仓库里的 GMamba / Hypergraphmamba backbone 对比：固定 hidden dim，
扫描序列长度 L（节点数/超边数），记录前向+反向一次的墙钟时间和显存峰值。

预期现象: attention 基线的时间/显存应该随 L 近似二次增长，Mamba 系列应该
近似线性增长；这条实验不需要真实数据集，也不需要训练，几分钟就能出结果，
建议作为论文里效率对比图的直接来源。

用法
----
    python 09_efficiency_scalability_benchmark.py \
        --seq-lengths 64 128 256 512 1024 2048 4096 \
        --hidden 64 --out-dir ./outputs_efficiency
"""

import argparse
import csv
import os
import sys
import time

import torch
import torch.nn as nn

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.abspath(os.path.join(_THIS_DIR, "..", ".."))
for p in (_THIS_DIR, _REPO_ROOT):
    if p not in sys.path:
        sys.path.insert(0, p)


class SelfAttentionBaseline(nn.Module):
    """最简单的单头 self-attention block，代表 O(L^2) 的高阶 attention 基线
    (CAN / SAN / 拓扑 transformer 的核心复杂度瓶颈都在这里)。
    """

    def __init__(self, d_model):
        super().__init__()
        self.attn = nn.MultiheadAttention(d_model, num_heads=4, batch_first=True)
        self.norm = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(nn.Linear(d_model, 4 * d_model), nn.GELU(), nn.Linear(4 * d_model, d_model))

    def forward(self, x):
        # x: [1, L, D]
        h, _ = self.attn(x, x, x, need_weights=False)
        x = self.norm(x + h)
        x = x + self.ffn(x)
        return x


def build_mamba_block(d_model):
    from mamba_ssm import Mamba

    return Mamba(d_model=d_model, d_state=16, d_conv=4, expand=2)


def measure_once(module, x, device):
    if device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(device)
    x = x.clone().requires_grad_(True)

    t0 = time.perf_counter()
    out = module(x)
    loss = out.float().pow(2).sum()
    loss.backward()
    if device.type == "cuda":
        torch.cuda.synchronize()
    t1 = time.perf_counter()

    peak_mem = torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else float("nan")
    return (t1 - t0), peak_mem


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seq-lengths", type=int, nargs="+", default=[64, 128, 256, 512, 1024, 2048, 4096])
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--repeats", type=int, default=5, help="每个长度重复几次取平均，减少抖动")
    parser.add_argument("--out-dir", type=str, default="./outputs_efficiency")
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()

    device = torch.device("cpu") if args.cpu or not torch.cuda.is_available() else torch.device("cuda")
    if device.type == "cpu":
        print("[警告] CPU 上 mamba_ssm 大概率跑不了；attention 基线部分仍然可以在 CPU 上跑。")

    os.makedirs(args.out_dir, exist_ok=True)
    rows = []

    attn_module = SelfAttentionBaseline(args.hidden).to(device)
    try:
        mamba_module = build_mamba_block(args.hidden).to(device)
        has_mamba = True
    except Exception as e:  # noqa: BLE001
        print(f"[警告] 无法构建 mamba_ssm 模块 ({e})，本次只跑 attention 基线。")
        mamba_module = None
        has_mamba = False

    for L in args.seq_lengths:
        x = torch.randn(1, L, args.hidden, device=device)

        attn_times, attn_mems = [], []
        for _ in range(args.repeats):
            t, m = measure_once(attn_module, x, device)
            attn_times.append(t)
            attn_mems.append(m)

        row = {
            "seq_len": L,
            "attn_time_sec": sum(attn_times) / len(attn_times),
            "attn_peak_mem_mb": sum(attn_mems) / len(attn_mems) if device.type == "cuda" else float("nan"),
        }

        if has_mamba:
            mamba_times, mamba_mems = [], []
            for _ in range(args.repeats):
                t, m = measure_once(mamba_module, x, device)
                mamba_times.append(t)
                mamba_mems.append(m)
            row["mamba_time_sec"] = sum(mamba_times) / len(mamba_times)
            row["mamba_peak_mem_mb"] = sum(mamba_mems) / len(mamba_mems) if device.type == "cuda" else float("nan")
        else:
            row["mamba_time_sec"] = float("nan")
            row["mamba_peak_mem_mb"] = float("nan")

        print(f"L={L:5d}  attn={row['attn_time_sec']*1000:.2f}ms  mamba={row['mamba_time_sec']*1000:.2f}ms")
        rows.append(row)

    csv_path = os.path.join(args.out_dir, "results.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    seq_lengths = [r["seq_len"] for r in rows]

    axes[0].plot(seq_lengths, [r["attn_time_sec"] for r in rows], marker="o", label="self-attention (O(L^2))")
    axes[0].plot(seq_lengths, [r["mamba_time_sec"] for r in rows], marker="s", label="Mamba (O(L))")
    axes[0].set_xlabel("sequence length L")
    axes[0].set_ylabel("time per fwd+bwd (s)")
    axes[0].set_xscale("log")
    axes[0].set_yscale("log")
    axes[0].set_title("wall-clock time vs sequence length")
    axes[0].legend(fontsize=8)

    if device.type == "cuda":
        axes[1].plot(seq_lengths, [r["attn_peak_mem_mb"] for r in rows], marker="o", label="self-attention")
        axes[1].plot(seq_lengths, [r["mamba_peak_mem_mb"] for r in rows], marker="s", label="Mamba")
        axes[1].set_ylabel("peak memory (MB)")
        axes[1].set_yscale("log")
    else:
        axes[1].text(0.5, 0.5, "显存曲线需要 CUDA 设备", ha="center", va="center")
    axes[1].set_xlabel("sequence length L")
    axes[1].set_xscale("log")
    axes[1].set_title("peak memory vs sequence length")
    axes[1].legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(os.path.join(args.out_dir, "results.png"), dpi=150)
    plt.close(fig)

    print(f"结果已保存到 {args.out_dir}/results.csv 和 {args.out_dir}/results.png")


if __name__ == "__main__":
    main()
