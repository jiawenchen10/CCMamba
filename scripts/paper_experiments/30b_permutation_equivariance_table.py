"""Build the permutation-equivariance table for CCMamba variants.

This script measures

    eps_eq = ||F(PX, PIP^T) - P F(X, I)||_F / (||F(X, I)||_F + eps)

on rank-preserving random permutations. It also reports a graph-level
prediction gap,

    ||g(PCC) - g(CC)||_F / (||g(CC)||_F + eps),

when logits are available after the readout.

The default model list matches the paper table:
GAT, CCMamba-S (Forward), CCMamba-S (BiMamba), and CCMamba-K.
Pass trained checkpoints via environment variables in
``scripts/paper_experiments/30b_permutation_equivariance_table.sh``.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import os
import random
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable

import hydra
import numpy as np
import torch
from omegaconf import OmegaConf
from torch_geometric.data import Data

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Registers TopoBench Hydra resolvers.
import topobench.run as _topobench_run  # noqa: F401
from topobench.data.preprocessor import PreProcessor


_GAP_UTILS_PATH = PROJECT_ROOT / "scripts" / "paper_experiments" / "30_ccmamba_s_equivariance_gap.py"
_GAP_UTILS_SPEC = importlib.util.spec_from_file_location("ccmamba_s_equivariance_gap_utils", _GAP_UTILS_PATH)
gap_utils = importlib.util.module_from_spec(_GAP_UTILS_SPEC)
assert _GAP_UTILS_SPEC is not None and _GAP_UTILS_SPEC.loader is not None
_GAP_UTILS_SPEC.loader.exec_module(gap_utils)


@dataclass
class ModelSpec:
    label: str
    dataset: str
    model: str
    transforms: str | None = None
    checkpoint_env: str | None = None
    overrides: list[str] = field(default_factory=list)


DEFAULT_SPECS = [
    ModelSpec(
        label="GAT",
        dataset="graph/MUTAG",
        model="graph/gat_no_edge_attr",
        checkpoint_env="GAT_CKPT",
    ),
    ModelSpec(
        label="CCMamba-S (Forward)",
        dataset="graph/MUTAG",
        model="cell/ccmamba_ablation",
        transforms="exp_cell/g2c_cycle",
        checkpoint_env="CCMAMBA_S_FORWARD_CKPT",
        overrides=["model.backbone.variant=forward_only"],
    ),
    ModelSpec(
        label="CCMamba-S (BiMamba)",
        dataset="graph/MUTAG",
        model="cell/ccmamba_ablation",
        transforms="exp_cell/g2c_cycle",
        checkpoint_env="CCMAMBA_S_BIMAMBA_CKPT",
        overrides=["model.backbone.variant=full"],
    ),
    ModelSpec(
        label="CCMamba-K",
        dataset="graph/MUTAG",
        model="cell/ccmamba_k",
        transforms="exp_cell/g2c_cycle",
        checkpoint_env="CCMAMBA_K_CKPT",
    ),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="results/30b_permutation_equivariance_table")
    parser.add_argument(
        "--dataset",
        default=None,
        help="Override the dataset for all default specs, e.g. graph/PROTEINS.",
    )
    parser.add_argument("--samples", type=int, default=32)
    parser.add_argument("--permutations", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--models",
        default="all",
        help="Comma-separated labels from the default table, or all.",
    )
    parser.add_argument(
        "--sanity",
        action="store_true",
        help="Allow randomly initialized models when a checkpoint env var is unset.",
    )
    return parser.parse_args()


def compose_cfg(spec: ModelSpec, dataset_override: str | None = None):
    dataset = dataset_override or spec.dataset
    overrides = [
        f"dataset={dataset}",
        f"model={spec.model}",
        "logger=csv",
        "train=false",
        "test=false",
    ]
    if spec.transforms:
        overrides.append(f"transforms={spec.transforms}")
    overrides.extend(spec.overrides)
    return hydra.compose(config_name="run.yaml", overrides=overrides)


def instantiate_model(cfg):
    return hydra.utils.instantiate(
        cfg.model,
        evaluator=cfg.evaluator,
        optimizer=cfg.optimizer,
        loss=cfg.loss,
    )


def load_samples(cfg, limit: int) -> list[Data]:
    loader = hydra.utils.instantiate(cfg.dataset.loader)
    dataset, dataset_dir = loader.load()
    preprocessor = PreProcessor(dataset, dataset_dir, cfg.get("transforms"))
    _, _, test = preprocessor.load_dataset_splits(cfg.dataset.split_params)
    samples = []
    for i in range(min(limit, len(test))):
        item = test[i]
        if isinstance(item, tuple) and len(item) == 2:
            values, keys = item
            item = Data.from_dict(dict(zip(keys, values)))
        samples.append(item)
    return samples


def load_checkpoint(model: torch.nn.Module, checkpoint: str | None, sanity: bool) -> str:
    if checkpoint:
        state = torch.load(checkpoint, map_location="cpu")
        state = state.get("state_dict", state)
        model.load_state_dict(state, strict=False)
        return checkpoint
    if sanity:
        return "RANDOM_INIT_SANITY"
    raise FileNotFoundError(
        "No checkpoint was provided. Set the corresponding *_CKPT environment "
        "variable or pass --sanity for an implementation-only check."
    )


def rank_tensors(data: Data) -> Dict[int, torch.Tensor]:
    return gap_utils._rank_tensors(data)


def ensure_rank_batches(data: Data) -> Data:
    return gap_utils._ensure_rank_batches(data)


def permute_data(data: Data, perms: Dict[int, torch.Tensor]) -> Data:
    return gap_utils.permute_data(data, perms)


def extract_rank_outputs(model_out: dict) -> Dict[int, torch.Tensor]:
    return gap_utils._extract_outputs(model_out)


def forward_parts(model, sample: Data) -> tuple[Dict[int, torch.Tensor], torch.Tensor | None]:
    sample = ensure_rank_batches(sample)
    encoded = model.feature_encoder(sample) if model.feature_encoder is not None else sample
    encoded = ensure_rank_batches(encoded)
    model_out = model.backbone(encoded)
    rank_out = extract_rank_outputs(model_out)
    logits = None
    if model.readout is not None:
        readout_out = model.readout(model_out=model_out, batch=sample)
        logits = readout_out.get("logits")
    return rank_out, logits


def summarize(values: Iterable[float]) -> dict:
    values = list(values)
    if not values:
        return {"mean": None, "std": None, "max": None, "n": 0}
    return {
        "mean": float(np.mean(values)),
        "std": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
        "max": float(np.max(values)),
        "n": len(values),
    }


def evaluate_spec(spec: ModelSpec, args: argparse.Namespace, cfg) -> tuple[list[dict], dict]:
    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    model = instantiate_model(cfg)
    checkpoint = os.environ.get(spec.checkpoint_env or "", "")
    checkpoint_used = load_checkpoint(model, checkpoint or None, args.sanity)
    model.to(device).eval()

    samples = load_samples(cfg, args.samples)
    rows = []
    pred_gaps = []

    for sample_id, sample in enumerate(samples):
        sample = sample.to(device)
        with torch.no_grad():
            ref_ranks, ref_logits = forward_parts(model, sample.clone())
        rank_sizes = {
            rank: int(value.size(0))
            for rank, value in rank_tensors(sample).items()
            if value.dim() >= 2 and value.size(0) > 1
        }
        for perm_id in range(args.permutations):
            generator = torch.Generator(device=device).manual_seed(
                args.seed + sample_id * 100003 + perm_id
            )
            perms = {
                rank: torch.randperm(size, generator=generator, device=device)
                for rank, size in rank_sizes.items()
            }
            permuted = permute_data(sample.clone(), perms)
            with torch.no_grad():
                out_ranks, out_logits = forward_parts(model, permuted)

            for rank, ref in ref_ranks.items():
                if rank not in out_ranks or rank not in perms:
                    continue
                expected = ref[perms[rank]]
                gap = torch.linalg.vector_norm(out_ranks[rank] - expected) / (
                    torch.linalg.vector_norm(ref).clamp_min(1e-12)
                )
                rows.append(
                    {
                        "model": spec.label,
                        "sample": sample_id,
                        "permutation": perm_id,
                        "rank": rank,
                        "metric": "equivariance_error",
                        "value": float(gap.cpu()),
                    }
                )

            if ref_logits is not None and out_logits is not None:
                pred_gap = torch.linalg.vector_norm(out_logits - ref_logits) / (
                    torch.linalg.vector_norm(ref_logits).clamp_min(1e-12)
                )
                pred_gaps.append(float(pred_gap.cpu()))
                rows.append(
                    {
                        "model": spec.label,
                        "sample": sample_id,
                        "permutation": perm_id,
                        "rank": "prediction",
                        "metric": "prediction_gap",
                        "value": float(pred_gap.cpu()),
                    }
                )

    rank_summary = {}
    for rank in [0, 1]:
        rank_summary[f"rank{rank}"] = summarize(
            row["value"]
            for row in rows
            if row["metric"] == "equivariance_error" and row["rank"] == rank
        )
    summary = {
        "model": spec.label,
        "dataset": args.dataset or spec.dataset,
        "config": spec.model,
        "transforms": spec.transforms,
        "checkpoint": checkpoint_used,
        "samples": args.samples,
        "permutations": args.permutations,
        "rank0": rank_summary["rank0"],
        "rank1": rank_summary["rank1"],
        "prediction_gap": summarize(pred_gaps),
    }
    return rows, summary


def write_outputs(output_dir: Path, rows: list[dict], summaries: list[dict]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "permutation_equivariance_raw.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["model", "sample", "permutation", "rank", "metric", "value"])
        writer.writeheader()
        writer.writerows(rows)

    with (output_dir / "permutation_equivariance_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summaries, handle, indent=2)

    with (output_dir / "permutation_equivariance_table.csv").open("w", newline="", encoding="utf-8") as handle:
        fieldnames = [
            "Model",
            "Rank-0 epsilon_eq mean",
            "Rank-0 epsilon_eq std",
            "Rank-1 epsilon_eq mean",
            "Rank-1 epsilon_eq std",
            "Prediction gap mean",
            "Prediction gap std",
        ]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for item in summaries:
            writer.writerow(
                {
                    "Model": item["model"],
                    "Rank-0 epsilon_eq mean": item["rank0"]["mean"],
                    "Rank-0 epsilon_eq std": item["rank0"]["std"],
                    "Rank-1 epsilon_eq mean": item["rank1"]["mean"],
                    "Rank-1 epsilon_eq std": item["rank1"]["std"],
                    "Prediction gap mean": item["prediction_gap"]["mean"],
                    "Prediction gap std": item["prediction_gap"]["std"],
                }
            )

    def fmt(stat: dict) -> str:
        if stat["mean"] is None:
            return "--"
        return f"${stat['mean']:.2e}\\pm{stat['std']:.2e}$"

    dataset_name = summaries[0]["dataset"] if summaries else "the dataset"
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        rf"\caption{{Permutation equivariance error on {dataset_name} under rank-preserving random permutations. Lower is better; values near numerical precision indicate permutation equivariance.}}",
        r"\label{tab:ccmamba_equivariance}",
        r"\begin{tabular}{lccc}",
        r"\toprule",
        r"Model & Rank-0 $\epsilon_{\mathrm{eq}}$ & Rank-1 $\epsilon_{\mathrm{eq}}$ & Prediction gap \\",
        r"\midrule",
    ]
    for item in summaries:
        lines.append(
            f"{item['model']} & {fmt(item['rank0'])} & {fmt(item['rank1'])} & {fmt(item['prediction_gap'])} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    (output_dir / "permutation_equivariance_table.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    torch.set_num_threads(1)
    random.seed(args.seed)
    np.random.seed(args.seed)
    selected = {x.strip() for x in args.models.split(",")} if args.models != "all" else None
    specs = [spec for spec in DEFAULT_SPECS if selected is None or spec.label in selected]
    rows = []
    summaries = []
    with hydra.initialize(version_base="1.3", config_path="../../configs"):
        for spec in specs:
            cfg = compose_cfg(spec, args.dataset)
            spec_rows, summary = evaluate_spec(spec, args, OmegaConf.create(OmegaConf.to_container(cfg, resolve=False)))
            rows.extend(spec_rows)
            summaries.append(summary)
            print(f"{spec.label}: rank0={summary['rank0']['mean']} rank1={summary['rank1']['mean']} pred={summary['prediction_gap']['mean']}")
    write_outputs(Path(args.output_dir), rows, summaries)
    print(f"Wrote permutation equivariance table to {args.output_dir}")


if __name__ == "__main__":
    main()
