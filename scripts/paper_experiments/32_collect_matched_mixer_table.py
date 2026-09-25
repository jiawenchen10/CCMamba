"""Collect matched mixer results and emit the LaTeX table."""

from __future__ import annotations

import argparse
import csv
import re
from collections import defaultdict
from pathlib import Path

import numpy as np


MIXER_ORDER = [
    ("incidence_mp", "Incidence-MP"),
    ("gated_incidence_mp", "Gated Incidence-MP"),
    ("incidence_softmax", "Incidence-Softmax"),
    ("incidence_kernel_attn", "Incidence-Kernel Attn."),
    ("ccmamba_k", r"\textbf{CCMamba-K}"),
]
BENCHMARK_ORDER = ["MUTAG", "Cora", "MANTRA"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-root", default="results/32_matched_mixer_comparison")
    parser.add_argument("--output-prefix", default=None)
    parser.add_argument(
        "--reference-mixer",
        default="incidence_mp",
        help="Mixer used as 1.00x reference for time and memory.",
    )
    parser.add_argument(
        "--benchmarks",
        default=None,
        help="Space- or comma-separated benchmark order. Defaults to manifest/metric order.",
    )
    return parser.parse_args()


def read_manifest(results_root: Path) -> list[dict]:
    manifest = results_root / "manifest.tsv"
    if not manifest.exists():
        return []
    with manifest.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def parse_metric_file(path: Path) -> dict:
    text = path.read_text(encoding="utf-8", errors="ignore")
    out = {}
    patterns = {
        "accuracy": r"Accuracy:\s*([0-9.]+)",
        "time_sec": r"Total Training Time:\s*([0-9.]+)\s*seconds",
        "gpu_delta_peak_mb": r"GPU Delta Peak Memory:\s*([0-9.]+)\s*MB",
        "gpu_peak_mb": r"GPU Peak Memory:\s*([0-9.]+)\s*MB",
        "seed": r"Seed:\s*([0-9]+)",
        "data_seed": r"Data Seed:\s*([0-9]+)",
        "model": r"Model:\s*(.+)",
        "dataset": r"Dataset:\s*(.+)",
    }
    for key, pattern in patterns.items():
        match = re.search(pattern, text)
        if not match:
            continue
        value = match.group(1).strip()
        if key in {"accuracy", "time_sec", "gpu_delta_peak_mb", "gpu_peak_mb"}:
            out[key] = float(value)
        elif key in {"seed", "data_seed"}:
            out[key] = int(value)
        else:
            out[key] = value
    return out


def discover_metrics(results_root: Path) -> list[dict]:
    rows = []
    metrics_root = results_root / "metrics"
    for path in metrics_root.rglob("final_metrics.txt"):
        item = parse_metric_file(path)
        if not item:
            continue
        item["path"] = str(path)
        model_name = item.get("model", "")
        item["mixer"] = "unknown"
        item["benchmark"] = item.get("dataset", "unknown")
        if model_name.startswith("MatchedMixer_"):
            suffix = model_name[len("MatchedMixer_") :]
            for mixer, _ in MIXER_ORDER:
                prefix = f"{mixer}_"
                if suffix.startswith(prefix):
                    item["mixer"] = mixer
                    item["benchmark"] = suffix[len(prefix) :]
                    break
        rows.append(item)
    return rows


def mean_std(values):
    values = [float(x) for x in values if x is not None]
    if not values:
        return None, None
    mean = float(np.mean(values))
    std = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
    return mean, std


def fmt_acc(mean, std, bold=False):
    if mean is None:
        return "--"
    body = f"{100.0 * mean:.2f}{{\\pm}}{100.0 * std:.2f}"
    return f"$\\mathbf{{{body}}}$" if bold else f"${body}$"


def fmt_ratio(value, bold=False):
    if value is None:
        return "--"
    body = f"{value:.2f}\\times"
    return f"$\\mathbf{{{body}}}$" if bold else f"${body}$"


def infer_benchmarks(rows: list[dict], manifest_rows: list[dict], requested: str | None) -> list[str]:
    if requested:
        return [x for x in re.split(r"[\s,]+", requested.strip()) if x]

    seen = []
    for row in manifest_rows:
        benchmark = row.get("benchmark")
        if benchmark and benchmark not in seen:
            seen.append(benchmark)
    for row in rows:
        benchmark = row.get("benchmark")
        if benchmark and benchmark not in seen:
            seen.append(benchmark)
    return seen or BENCHMARK_ORDER


def summarize(rows: list[dict], reference_mixer: str, benchmarks: list[str]) -> list[dict]:
    by_mixer_bench = defaultdict(list)
    for row in rows:
        by_mixer_bench[(row["mixer"], row["benchmark"])].append(row)

    ref_time = []
    ref_mem = []
    for bench in benchmarks:
        for row in by_mixer_bench.get((reference_mixer, bench), []):
            ref_time.append(row.get("time_sec"))
            ref_mem.append(row.get("gpu_delta_peak_mb", row.get("gpu_peak_mb")))
    ref_time_mean, _ = mean_std(ref_time)
    ref_mem_mean, _ = mean_std(ref_mem)

    summary = []
    for mixer, label in MIXER_ORDER:
        item = {"mixer": mixer, "label": label}
        all_times = []
        all_mems = []
        for bench in benchmarks:
            bench_rows = by_mixer_bench.get((mixer, bench), [])
            acc_mean, acc_std = mean_std(row.get("accuracy") for row in bench_rows)
            item[f"{bench}_mean"] = acc_mean
            item[f"{bench}_std"] = acc_std
            all_times.extend(row.get("time_sec") for row in bench_rows)
            all_mems.extend(row.get("gpu_delta_peak_mb", row.get("gpu_peak_mb")) for row in bench_rows)
        time_mean, _ = mean_std(all_times)
        mem_mean, _ = mean_std(all_mems)
        item["time_ratio"] = (
            time_mean / ref_time_mean if time_mean is not None and ref_time_mean else None
        )
        item["memory_ratio"] = (
            mem_mean / ref_mem_mean if mem_mean is not None and ref_mem_mean else None
        )
        summary.append(item)
    return summary


def write_csv(path: Path, summary: list[dict], benchmarks: list[str]) -> None:
    fields = ["mixer"]
    for bench in benchmarks:
        fields.extend([f"{bench}_mean", f"{bench}_std"])
    fields.extend(["time_ratio", "memory_ratio"])
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows({k: row.get(k) for k in fields} for row in summary)


def write_tex(path: Path, summary: list[dict], benchmarks: list[str]) -> None:
    column_spec = "l" + ("c" * (len(benchmarks) + 2))
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{",
        r"Matched comparison of equivariant intra-rank mixers.",
        r"All methods use identical incidence structures, rank features,",
        r"inter-rank fusion, model depth, hidden dimension, and training",
        r"protocol; only the intra-rank mixer is replaced.",
        r"}",
        r"\label{tab:matched_mixer}",
        r"\setlength{\tabcolsep}{3.0pt}",
        r"\renewcommand{\arraystretch}{1.1}",
        rf"\begin{{tabular}}{{{column_spec}}}",
        r"\toprule",
        " ".join(
            [r"\textbf{Mixer}"]
            + [rf"& \textbf{{{bench}}}" for bench in benchmarks]
            + [r"& \textbf{Time}", r"& \textbf{Memory} \\"]
        ),
        r"\midrule",
    ]
    for idx, row in enumerate(summary):
        bold = row["mixer"] == "ccmamba_k"
        cells = [row["label"]]
        cells.extend(
            f"& {fmt_acc(row.get(f'{bench}_mean'), row.get(f'{bench}_std'), bold)}"
            for bench in benchmarks
        )
        cells.extend(
            [
                f"& {fmt_ratio(row.get('time_ratio'), bold)}",
                f"& {fmt_ratio(row.get('memory_ratio'), bold)} \\\\",
            ]
        )
        lines.append(
            " ".join(cells)
        )
        if idx != len(summary) - 1:
            lines.append("")
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    results_root = Path(args.results_root)
    output_prefix = Path(args.output_prefix) if args.output_prefix else results_root
    output_prefix.mkdir(parents=True, exist_ok=True)

    manifest_rows = read_manifest(results_root)
    metric_rows = discover_metrics(results_root)
    if not metric_rows:
        print(f"No final_metrics.txt files found under {results_root / 'metrics'}")
        if manifest_rows:
            failed = [row for row in manifest_rows if row.get("status") not in {"complete", "dry-run"}]
            print(f"Manifest rows: {len(manifest_rows)}; failed rows: {len(failed)}")
        return

    benchmarks = infer_benchmarks(metric_rows, manifest_rows, args.benchmarks)
    summary = summarize(metric_rows, args.reference_mixer, benchmarks)
    write_csv(output_prefix / "matched_mixer_summary.csv", summary, benchmarks)
    write_tex(output_prefix / "matched_mixer_table.tex", summary, benchmarks)
    print(f"Wrote {output_prefix / 'matched_mixer_summary.csv'}")
    print(f"Wrote {output_prefix / 'matched_mixer_table.tex'}")


if __name__ == "__main__":
    main()
