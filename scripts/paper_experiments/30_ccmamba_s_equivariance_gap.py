"""Measure the rank-wise equivariance gap of CCMamba-S.

The script evaluates a trained TopoBench model on preprocessed samples. For
each sample it applies one independent permutation to every available rank,
permutes the corresponding incidence/Laplacian structures, and compares the
permuted output with the permuted reference output.

This is deliberately implemented at the backbone-wrapper boundary so that the
reported gap is about the representation map, before task readout/pooling.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import sys
from pathlib import Path
from typing import Dict, Iterable

import hydra
import numpy as np
import torch
from omegaconf import OmegaConf
from torch_geometric.data import Data

# Direct script execution starts with `scripts/paper_experiments` on sys.path.
# Add the repository root so the same entry point works under nohup and SSH.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Register the same Hydra resolvers used by `python -m topobench`.
import topobench.run as _topobench_run  # noqa: F401
from topobench.data.preprocessor import PreProcessor


DOMAIN_DEFAULTS = {
    "cell": ("cell/ccmamba", "exp_cell/g2c_cycle"),
    "simplicial": ("simplicial/smamba", "exp_simplicial/g2s_clique"),
    "graph": ("graph/gmamba", None),
    "hypergraph": ("hypergraph/hypergraphmamba", "exp_hypergraph/g2h_khop"),
}


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--domain", choices=sorted(DOMAIN_DEFAULTS), required=True)
    parser.add_argument("--dataset", required=True, help="TopoBench dataset choice, e.g. graph/MUTAG")
    parser.add_argument("--model", default=None, help="Hydra model choice; defaults to the domain CCMamba-S")
    parser.add_argument("--transforms", default=None)
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--output-dir", default="results/30_ccmamba_s_equivariance_gap")
    parser.add_argument("--samples", type=int, default=32)
    parser.add_argument("--permutations", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--layers", default="1,2,4,8")
    parser.add_argument("--cell-count-bins", default="auto")
    parser.add_argument("--d-state", default="8,16,32,64")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--sanity", action="store_true", help="Use a randomly initialized model when no checkpoint is provided")
    return parser.parse_args()


def _dense_or_sparse_matmul(left: torch.Tensor, matrix: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    if matrix.is_sparse:
        return torch.sparse.mm(left, torch.sparse.mm(matrix, right))
    return left @ matrix @ right


def _permute_square(matrix: torch.Tensor, perm: torch.Tensor) -> torch.Tensor:
    if matrix is None or matrix.dim() != 2 or matrix.size(0) != matrix.size(1):
        return matrix
    return _dense_or_sparse_matmul(
        torch.eye(matrix.size(0), device=matrix.device, dtype=matrix.dtype)[perm],
        matrix,
        torch.eye(matrix.size(1), device=matrix.device, dtype=matrix.dtype)[:, perm],
    )


def _permute_incidence(matrix: torch.Tensor, row_perm: torch.Tensor, col_perm: torch.Tensor) -> torch.Tensor:
    if matrix is None or matrix.dim() != 2:
        return matrix
    left = torch.eye(matrix.size(0), device=matrix.device, dtype=matrix.dtype)[row_perm]
    right = torch.eye(matrix.size(1), device=matrix.device, dtype=matrix.dtype)[:, col_perm]
    return _dense_or_sparse_matmul(left, matrix, right)


def _permute_edge_index(edge_index: torch.Tensor, inverse: torch.Tensor) -> torch.Tensor:
    return inverse[edge_index]


def _rank_tensors(data: Data) -> Dict[int, torch.Tensor]:
    result = {}
    for key in data.keys():
        if key.startswith("x_") and key[2:].isdigit():
            result[int(key[2:])] = getattr(data, key)
    if "x" in data and 0 not in result:
        result[0] = data.x
    return result


def permute_data(data: Data, perms: Dict[int, torch.Tensor]) -> Data:
    """Apply independent rank permutations to a preprocessed TopoBench sample."""
    out = data.clone()
    inverses = {rank: perm.argsort() for rank, perm in perms.items()}

    for rank, perm in perms.items():
        key = f"x_{rank}"
        if key in out:
            out[key] = out[key][perm]
        if rank == 0 and "x" in out:
            out.x = out.x[perm]
        for name in (f"hodge_laplacian_{rank}", f"adjacency_{rank}", f"coadjacency_{rank}"):
            if name in out:
                out[name] = _permute_square(out[name], perm)

    for key in list(out.keys()):
        value = getattr(out, key)
        if not isinstance(value, torch.Tensor):
            continue
        if key == "edge_index" and 0 in inverses:
            out.edge_index = _permute_edge_index(value, inverses[0])
        elif key.startswith("incidence_") and key[len("incidence_"):].isdigit():
            rank = int(key[len("incidence_"):])
            if rank in perms and rank - 1 in perms:
                out[key] = _permute_incidence(value, perms[rank - 1], inverses[rank])
        elif key == "incidence_hyperedges" and 0 in inverses:
            if value.is_sparse:
                coo = value.coalesce()
                indices = coo.indices().clone()
                indices[0] = inverses[0][indices[0]]
                out[key] = torch.sparse_coo_tensor(
                    indices, coo.values(), coo.size(), device=value.device
                ).coalesce()
            else:
                out[key] = value.clone()
                out[key][0] = inverses[0][value[0]]
        elif key.endswith("_index") and key.startswith("edge") and 0 in inverses:
            out[key] = _permute_edge_index(value, inverses[0])
    return out


def _extract_outputs(model_out: dict) -> Dict[int, torch.Tensor]:
    outputs = {}
    for key, value in model_out.items():
        if key.startswith("x_") and key[2:].isdigit() and isinstance(value, torch.Tensor):
            outputs[int(key[2:])] = value
        elif key.startswith("rank_") and key[5:].isdigit() and isinstance(value, torch.Tensor):
            outputs[int(key[5:])] = value
        elif key == "hyperedge" and isinstance(value, torch.Tensor):
            outputs[1] = value
    return outputs


def _ensure_rank_batches(data: Data) -> Data:
    for rank, value in _rank_tensors(data).items():
        key = f"batch_{rank}"
        if key not in data:
            setattr(data, key, torch.zeros(value.size(0), dtype=torch.long, device=value.device))
    return data


def _model_from_cfg(cfg):
    return hydra.utils.instantiate(
        cfg.model,
        evaluator=cfg.evaluator,
        optimizer=cfg.optimizer,
        loss=cfg.loss,
    )


def _compose(args: argparse.Namespace):
    model_choice, transform_choice = DOMAIN_DEFAULTS[args.domain]
    model_choice = args.model or model_choice
    transform_choice = args.transforms if args.transforms is not None else transform_choice
    overrides = [f"dataset={args.dataset}", f"model={model_choice}", "logger=csv", "train=false", "test=false"]
    if transform_choice:
        overrides.append(f"transforms={transform_choice}")
    return hydra.compose(config_name="run.yaml", overrides=overrides)


def _copy_cfg(cfg):
    return OmegaConf.create(OmegaConf.to_container(cfg, resolve=False))


def _load_samples(cfg, limit: int):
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


def _evaluate(args, cfg, layer_override=None, d_state_override=None):
    if layer_override is not None:
        for key in ("n_layers", "num_layers"):
            if key in cfg.model.backbone:
                cfg.model.backbone[key] = int(layer_override)
    if d_state_override is not None and "d_state" in cfg.model.backbone:
        cfg.model.backbone.d_state = int(d_state_override)

    model = _model_from_cfg(cfg)
    if args.checkpoint:
        state = torch.load(args.checkpoint, map_location="cpu")
        state = state.get("state_dict", state)
        model.load_state_dict(state, strict=False)
    elif not args.sanity:
        raise FileNotFoundError("A trained --checkpoint is required; pass --sanity only for implementation checks.")
    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    model.to(device).eval()

    samples = _load_samples(cfg, args.samples)
    rows = []
    for sample_id, sample in enumerate(samples):
        sample = sample.to(device)
        with torch.no_grad():
            sample = _ensure_rank_batches(sample)
            encoded_input = sample.clone()
            encoded = model.feature_encoder(encoded_input) if model.feature_encoder is not None else encoded_input
            encoded = _ensure_rank_batches(encoded)
            reference = _extract_outputs(model.backbone(encoded))
        if not reference:
            continue
        rank_sizes = {rank: int(value.size(0)) for rank, value in _rank_tensors(sample).items() if value.dim() >= 2}
        for perm_id in range(args.permutations):
            generator = torch.Generator(device=device).manual_seed(args.seed + sample_id * 100003 + perm_id)
            perms = {rank: torch.randperm(size, generator=generator, device=device) for rank, size in rank_sizes.items() if size > 1}
            permuted = permute_data(sample.clone(), perms)
            with torch.no_grad():
                permuted = _ensure_rank_batches(permuted)
                encoded_perm = model.feature_encoder(permuted) if model.feature_encoder is not None else permuted
                encoded_perm = _ensure_rank_batches(encoded_perm)
                transformed = _extract_outputs(model.backbone(encoded_perm))
            for rank, ref in reference.items():
                if rank not in transformed or rank not in perms:
                    continue
                expected = ref[perms[rank]]
                numerator = torch.linalg.vector_norm(transformed[rank] - expected)
                denominator = torch.linalg.vector_norm(ref).clamp_min(1e-12)
                rows.append({
                    "sample": sample_id,
                    "permutation": perm_id,
                    "rank": rank,
                    "n_total_cells": sum(rank_sizes.values()),
                    "gap": float((numerator / denominator).cpu()),
                })
    return rows


def _write_rows(path: Path, rows: Iterable[dict], metadata: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = list(rows)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["sample", "permutation", "rank", "n_total_cells", "gap"])
        writer.writeheader()
        writer.writerows(rows)
    summary = {}
    for row in rows:
        summary.setdefault(str(row["rank"]), []).append(row["gap"])
    summary_rows = [{"rank": int(rank), "mean": float(np.mean(values)), "std": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0, "max": float(np.max(values)), "n": len(values)} for rank, values in summary.items()]
    with path.with_name(path.stem + "_summary.json").open("w", encoding="utf-8") as handle:
        json.dump({"metadata": metadata, "ranks": summary_rows}, handle, indent=2)

    by_size = {}
    for row in rows:
        by_size.setdefault((int(row["n_total_cells"]), int(row["rank"])), []).append(float(row["gap"]))
    with path.with_name("cell_count_summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["n_total_cells", "rank", "mean", "std", "max", "n"])
        writer.writeheader()
        for (size, rank), values in sorted(by_size.items()):
            writer.writerow({
                "n_total_cells": size,
                "rank": rank,
                "mean": float(np.mean(values)),
                "std": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
                "max": float(np.max(values)),
                "n": len(values),
            })


def main():
    args = _parse_args()
    torch.set_num_threads(1)
    random.seed(args.seed)
    np.random.seed(args.seed)
    model_choice, _ = DOMAIN_DEFAULTS[args.domain]
    with hydra.initialize(version_base="1.3", config_path="../../configs"):
        cfg = _compose(args)
        base = Path(args.output_dir) / args.domain / Path(args.dataset).name
        rows = _evaluate(args, cfg)
        _write_rows(base / "baseline.csv", rows, vars(args))
        for value in [int(x) for x in args.layers.split(",") if x.strip()]:
            rows = _evaluate(args, _copy_cfg(cfg), layer_override=value)
            _write_rows(base / f"layers_{value}.csv", rows, {**vars(args), "layers": value})
        for value in [int(x) for x in args.d_state.split(",") if x.strip()]:
            rows = _evaluate(args, _copy_cfg(cfg), d_state_override=value)
            _write_rows(base / f"d_state_{value}.csv", rows, {**vars(args), "d_state": value})
    print(f"Wrote equivariance-gap results to {base}")


if __name__ == "__main__":
    main()
