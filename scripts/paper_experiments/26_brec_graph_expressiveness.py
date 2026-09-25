"""BREC graph expressiveness test for CCMamba-K(graph) and GIN.

This script adapts the official BREC base runner to the graph-domain models in
this repository. It evaluates graph-level embeddings with RPC (Reliable Paired
Comparisons) on BREC's paired graph dataset.
"""

from __future__ import annotations

import argparse
import csv
import logging
import os
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import networkx as nx
import numpy as np
import torch
import torch_geometric
from torch.nn import CosineEmbeddingLoss
from torch_geometric.data import Data, InMemoryDataset
from torch_geometric.loader import DataLoader
from torch_geometric.nn import global_add_pool, global_mean_pool
from torch_geometric.utils.convert import from_networkx
from tqdm import tqdm

from models.nn.graph.brec_backbones import BREC_METHOD_BACKBONES


NUM_RELABEL = 32
SAMPLE_NUM = 400
EPSILON_CMP = 1e-6
BREC_ZIP_URL = "https://github.com/GraphPKU/BREC/raw/main/BREC_data_all.zip"

PART_DICT = {
    "Basic": (0, 60),
    "Regular": (60, 160),
    "Extension": (160, 260),
    "CFI": (260, 360),
    "4-Vertex_Condition": (360, 380),
    "Distance_Regular": (380, 400),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the BREC RPC expressiveness benchmark."
    )
    parser.add_argument(
        "--model",
        choices=(
            "ccmamba-k",
            "gin",
            "gcn",
            "gat",
            "graphsage",
            "gmamba",
            *BREC_METHOD_BACKBONES.keys(),
        ),
        default="ccmamba-k",
        help="Graph model to evaluate.",
    )
    parser.add_argument(
        "--brec-root",
        type=Path,
        default=Path("data") / "BREC",
        help="Directory containing raw/brec_v3.npy and processed data.",
    )
    parser.add_argument(
        "--download",
        action="store_true",
        help="Download/extract BREC_data_all.zip if raw/brec_v3.npy is missing.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results") / "26_brec_graph_expressiveness",
    )
    parser.add_argument("--seed", type=int, default=2023)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--output-dim", type=int, default=16)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--d-state", type=int, default=16)
    parser.add_argument("--expand", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--kernel-dim", type=int, default=32)
    parser.add_argument("--structural-hidden", type=int, default=64)
    parser.add_argument("--residual-scale", type=float, default=0.5)
    parser.add_argument(
        "--aggregate-mode",
        choices=("unnormalized", "normalized", "remove_z"),
        default="unnormalized",
    )
    parser.add_argument(
        "--feature-map",
        choices=(
            "rff_gaussian",
            "rff_laplacian",
            "porf",
            "elu_plus_one",
            "relu",
            "identity",
        ),
        default="elu_plus_one",
    )
    parser.add_argument(
        "--no-layernorm",
        action="store_true",
        help="Disable LayerNorm inside CCMamba-K kernel/Mamba blocks.",
    )
    parser.add_argument("--gat-heads", type=int, default=4)
    parser.add_argument(
        "--pooling",
        choices=("sum", "mean"),
        default="sum",
        help="Graph-level pooling used after node embeddings.",
    )
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--margin", type=float, default=0.0)
    parser.add_argument("--loss-threshold", type=float, default=0.2)
    parser.add_argument("--threshold", type=float, default=72.34)
    parser.add_argument(
        "--pair-start",
        type=int,
        default=0,
        help="First BREC pair id to evaluate. Useful for smoke tests.",
    )
    parser.add_argument(
        "--pair-end",
        type=int,
        default=SAMPLE_NUM,
        help="One-past-last BREC pair id to evaluate.",
    )
    return parser.parse_args()


def setup_logging(output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    log_path = output_dir / "log.txt"
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[logging.FileHandler(log_path, encoding="utf-8"), logging.StreamHandler()],
        force=True,
    )


def ensure_brec_raw(root: Path, download: bool) -> None:
    raw_file = root / "raw" / "brec_v3.npy"
    if raw_file.exists():
        return
    if not download:
        raise FileNotFoundError(
            f"Missing {raw_file}. Re-run with --download or place BREC's "
            "brec_v3.npy at that location."
        )

    root.mkdir(parents=True, exist_ok=True)
    zip_path = root / "BREC_data_all.zip"
    logging.info("Downloading BREC data from %s", BREC_ZIP_URL)
    urllib.request.urlretrieve(BREC_ZIP_URL, zip_path)
    raw_file.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as archive:
        archive.extract("brec_v3.npy", raw_file.parent)


def graph6_to_pyg(graph6_bytes: bytes) -> Data:
    data = from_networkx(nx.from_graph6_bytes(graph6_bytes))
    data.x = torch.ones((data.num_nodes, 1), dtype=torch.float32)
    return data


class BRECDataset(InMemoryDataset):
    def __init__(
        self,
        root: str | os.PathLike[str],
        transform=None,
        pre_transform=None,
        pre_filter=None,
    ) -> None:
        super().__init__(root, transform, pre_transform, pre_filter)
        try:
            self.data, self.slices = torch.load(self.processed_paths[0], weights_only=False)
        except TypeError:
            self.data, self.slices = torch.load(self.processed_paths[0])

    @property
    def raw_file_names(self) -> list[str]:
        return ["brec_v3.npy"]

    @property
    def processed_file_names(self) -> list[str]:
        return ["brec_v3.pt"]

    def process(self) -> None:
        data_list = np.load(self.raw_paths[0], allow_pickle=True)
        data_list = [graph6_to_pyg(data) for data in tqdm(data_list)]
        if self.pre_filter is not None:
            data_list = [data for data in data_list if self.pre_filter(data)]
        if self.pre_transform is not None:
            data_list = [self.pre_transform(data) for data in data_list]
        data, slices = self.collate(data_list)
        torch.save((data, slices), self.processed_paths[0])


class GraphEmbeddingModel(torch.nn.Module):
    def __init__(self, args: argparse.Namespace) -> None:
        super().__init__()
        self.input_proj = torch.nn.Linear(1, args.hidden_dim)
        if args.model == "ccmamba-k":
            from models.nn.graph.graph_mamba_k import GMambaK

            self.backbone = GMambaK(
                in_channels=args.hidden_dim,
                out_channels=args.hidden_dim,
                num_layers=args.num_layers,
                d_state=args.d_state,
                expand=args.expand,
                dropout=args.dropout,
                norm="layer",
                kernel_dim=args.kernel_dim,
                structural_hidden=args.structural_hidden,
                residual_scale=args.residual_scale,
                aggregate_mode=args.aggregate_mode,
                feature_map=args.feature_map,
                use_layernorm=not args.no_layernorm,
            )
        elif args.model == "gmamba":
            from models.nn.graph.graph_mamba import GMamba

            self.backbone = GMamba(
                in_channels=args.hidden_dim,
                out_channels=args.hidden_dim,
                num_layers=args.num_layers,
                d_state=args.d_state,
                expand=args.expand,
                dropout=args.dropout,
                norm="batch",
            )
        elif args.model in ("gin", "gcn", "gat", "graphsage"):
            conv_type = {"gin": "gin", "gcn": "gcn", "gat": "gat", "graphsage": "sage"}[
                args.model
            ]
            from models.nn.graph.brec_backbones import ExpressiveGNN

            self.backbone = ExpressiveGNN(
                in_channels=args.hidden_dim,
                hidden_channels=args.hidden_dim,
                out_channels=args.hidden_dim,
                num_layers=args.num_layers,
                conv_type=conv_type,
                dropout=args.dropout,
                heads=args.gat_heads,
                norm="batch",
                act="relu",
            )
        elif args.model in BREC_METHOD_BACKBONES:
            backbone_cls = BREC_METHOD_BACKBONES[args.model]
            kwargs = {
                "in_channels": args.hidden_dim,
                "hidden_channels": args.hidden_dim,
                "out_channels": args.hidden_dim,
                "num_layers": args.num_layers,
                "dropout": args.dropout,
                "norm": "batch",
                "act": "relu",
            }
            if args.model in {"kp-gnn", "gnn-ak", "ppgn", "i2gnn", "sparsewl", "swl"}:
                kwargs["k_hops"] = max(2, min(args.num_layers + 1, 8))
            self.backbone = backbone_cls(**kwargs)
        else:
            raise ValueError(f"Unknown model: {args.model}")

        self.pooling = args.pooling
        self.head = torch.nn.Sequential(
            torch.nn.Linear(args.hidden_dim, args.hidden_dim),
            torch.nn.ReLU(),
            torch.nn.Dropout(args.dropout),
            torch.nn.Linear(args.hidden_dim, args.output_dim),
        )

    def forward(self, data: Data) -> torch.Tensor:
        x = self.input_proj(data.x.float())
        x = self.backbone(x, data.edge_index)
        if self.pooling == "sum":
            graph_emb = global_add_pool(x, data.batch)
        else:
            graph_emb = global_mean_pool(x, data.batch)
        return self.head(graph_emb)


def get_model(args: argparse.Namespace, device: torch.device) -> GraphEmbeddingModel:
    return GraphEmbeddingModel(args).to(device)


def t2_calculation(
    dataset: BRECDataset,
    model: torch.nn.Module,
    args: argparse.Namespace,
    device: torch.device,
    log_flag: bool = False,
) -> torch.Tensor:
    with torch.no_grad():
        loader = DataLoader(dataset, batch_size=args.batch_size)
        pred_0_list = []
        pred_1_list = []
        for data in loader:
            pred = model(data.to(device)).detach()
            pred_0_list.extend(pred[0::2])
            pred_1_list.extend(pred[1::2])

        x_mat = torch.cat([x.reshape(1, -1) for x in pred_0_list], dim=0).T
        y_mat = torch.cat([y.reshape(1, -1) for y in pred_1_list], dim=0).T
        if log_flag:
            logging.info("X_mean = %s", torch.mean(x_mat, dim=1))
            logging.info("Y_mean = %s", torch.mean(y_mat, dim=1))
        diff = x_mat - y_mat
        diff_mean = torch.mean(diff, dim=1).reshape(-1, 1)
        covariance = torch.cov(diff)
        inv_covariance = torch.linalg.pinv(covariance)
        return torch.mm(torch.mm(diff_mean.T, inv_covariance), diff_mean).squeeze()


def iter_parts(pair_start: int, pair_end: int):
    for part_name, (start, end) in PART_DICT.items():
        clipped_start = max(start, pair_start)
        clipped_end = min(end, pair_end)
        if clipped_start < clipped_end:
            yield part_name, clipped_start, clipped_end


def evaluate(
    dataset: BRECDataset,
    args: argparse.Namespace,
    device: torch.device,
) -> tuple[list[dict[str, object]], dict[str, object]]:
    correct_ids = []
    rows = []
    fail_in_reliability = 0
    loss_func = CosineEmbeddingLoss(margin=args.margin)
    total_pairs = max(0, args.pair_end - args.pair_start)

    for part_name, start_id, end_id in iter_parts(args.pair_start, args.pair_end):
        logging.info("%s part starting: [%d, %d)", part_name, start_id, end_id)
        part_correct = 0
        part_fail = 0
        tic = time.process_time()

        for pair_id in tqdm(range(start_id, end_id), desc=part_name):
            logging.info("Pair ID: %d", pair_id)
            model = get_model(args, device)
            optimizer = torch.optim.Adam(
                model.parameters(), lr=args.lr, weight_decay=args.weight_decay
            )
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer)

            train_slice = slice(
                pair_id * NUM_RELABEL * 2,
                (pair_id + 1) * NUM_RELABEL * 2,
            )
            reliability_slice = slice(
                (pair_id + SAMPLE_NUM) * NUM_RELABEL * 2,
                (pair_id + SAMPLE_NUM + 1) * NUM_RELABEL * 2,
            )
            dataset_traintest = dataset[train_slice]
            dataset_reliability = dataset[reliability_slice]

            model.train()
            last_loss = float("nan")
            for _ in range(args.epochs):
                traintest_loader = DataLoader(dataset_traintest, batch_size=args.batch_size)
                loss_all = 0.0
                for data in traintest_loader:
                    optimizer.zero_grad()
                    pred = model(data.to(device))
                    target = torch.full(
                        (len(pred) // 2,),
                        -1,
                        dtype=torch.long,
                        device=device,
                    )
                    loss = loss_func(pred[0::2], pred[1::2], target)
                    loss.backward()
                    optimizer.step()
                    loss_all += len(pred) / 2 * loss.item()
                last_loss = loss_all / NUM_RELABEL
                if last_loss < args.loss_threshold:
                    break
                scheduler.step(last_loss)

            model.eval()
            t2_traintest = t2_calculation(dataset_traintest, model, args, device, True)
            t2_reliability = t2_calculation(
                dataset_reliability, model, args, device, True
            )
            isomorphic_flag = (
                t2_traintest > args.threshold
                and not torch.isclose(t2_traintest, t2_reliability, atol=EPSILON_CMP)
            )
            reliability_flag = t2_reliability < args.threshold

            if isomorphic_flag:
                correct_ids.append(pair_id)
                part_correct += 1
            if not reliability_flag:
                fail_in_reliability += 1
                part_fail += 1

            row = {
                "part": part_name,
                "pair_id": pair_id,
                "correct": bool(isomorphic_flag),
                "reliability_pass": bool(reliability_flag),
                "t2_traintest": float(t2_traintest.cpu()),
                "t2_reliability": float(t2_reliability.cpu()),
                "last_loss": last_loss,
            }
            rows.append(row)
            logging.info(
                "pair=%d correct=%s reliability_pass=%s T2_train=%s T2_rel=%s",
                pair_id,
                isomorphic_flag,
                reliability_flag,
                t2_traintest,
                t2_reliability,
            )

        logging.info(
            "%s costs %.2fs; Correct in %d / %d; Fail in reliability %d / %d",
            part_name,
            time.process_time() - tic,
            part_correct,
            end_id - start_id,
            part_fail,
            end_id - start_id,
        )

    correct = len(correct_ids)
    summary = {
        "model": args.model,
        "seed": args.seed,
        "pair_start": args.pair_start,
        "pair_end": args.pair_end,
        "correct": correct,
        "total": total_pairs,
        "acc": round(correct / total_pairs, 4) if total_pairs else 0.0,
        "fail_in_reliability": fail_in_reliability,
        "real_correct": correct - fail_in_reliability,
        "correct_ids": correct_ids,
    }
    return rows, summary


def write_outputs(
    output_dir: Path,
    rows: list[dict[str, object]],
    summary: dict[str, object],
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "pair_results.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else [])
        if rows:
            writer.writeheader()
            writer.writerows(rows)

    with (output_dir / "summary.txt").open("w", encoding="utf-8") as f:
        f.write(
            "Real_correct\tCorrect\tFail\tTotal\tAcc\tSeed\tModel\n"
            f"{summary['real_correct']}\t{summary['correct']}\t"
            f"{summary['fail_in_reliability']}\t{summary['total']}\t"
            f"{summary['acc']}\t{summary['seed']}\t{summary['model']}\n"
        )
        f.write(f"correct_ids={summary['correct_ids']}\n")


def main() -> None:
    args = parse_args()
    if args.pair_start < 0 or args.pair_end > SAMPLE_NUM or args.pair_start >= args.pair_end:
        raise ValueError("--pair-start/--pair-end must define a non-empty range in [0, 400].")

    run_dir = args.output_dir / args.model / f"seed_{args.seed}"
    setup_logging(run_dir)
    logging.info("Args: %s", args)

    torch_geometric.seed_everything(args.seed)
    torch.backends.cudnn.deterministic = True
    requested_device = torch.device(args.device)
    device = requested_device if requested_device.type == "cpu" or torch.cuda.is_available() else torch.device("cpu")
    logging.info("Using device: %s", device)

    ensure_brec_raw(args.brec_root, args.download)
    dataset = BRECDataset(root=args.brec_root)
    rows, summary = evaluate(dataset, args, device)
    write_outputs(run_dir, rows, summary)
    logging.info("Summary: %s", summary)


if __name__ == "__main__":
    main()
