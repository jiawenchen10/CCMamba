"""Preflight checks for native hypergraph benchmark datasets."""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]
DATASET_CONFIG_DIR = ROOT / "configs" / "dataset" / "hypergraph"
HYPERGRAPH_IO_PATH = ROOT / "topobench" / "data" / "utils" / "hypergraph_io.py"


def _load_hypergraph_io():
    spec = importlib.util.spec_from_file_location("hypergraph_io", HYPERGRAPH_IO_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _load_yaml(path: Path) -> dict:
    with path.open(encoding="utf-8") as stream:
        return yaml.safe_load(stream) or {}


def _dataset_raw_dir(config: dict) -> Path:
    params = config["loader"]["parameters"]
    return (
        ROOT
        / "datasets"
        / params["data_domain"]
        / params["data_type"]
        / str(params["data_name"])
        / "raw"
    )


def check_dataset(name: str, hypergraph_io) -> tuple[bool, str]:
    path = DATASET_CONFIG_DIR / f"{name}.yaml"
    if not path.is_file():
        return False, f"{name}: missing config"

    config = _load_yaml(path)
    raw_dir = _dataset_raw_dir(config)
    data_name = str(config["loader"]["parameters"]["data_name"])
    expected_features = int(config["parameters"]["num_features"])
    expected_classes = int(config["parameters"]["num_classes"])

    data, resolved = hypergraph_io.load_hypergraph_benchmark_dataset(raw_dir, data_name)
    x_features = int(data.x.size(1))
    label_min = int(data.y.min())
    label_max = int(data.y.max())
    unique_labels = int(data.y.unique().numel())
    incidence = data.incidence_hyperedges.coalesce()
    indices = incidence.indices()
    num_nodes, num_hyperedges = incidence.shape

    problems: list[str] = []
    if x_features != expected_features:
        problems.append(f"features {x_features}!={expected_features}")
    if label_min < 0 or label_max >= expected_classes:
        problems.append(f"labels [{label_min},{label_max}] outside classes={expected_classes}")
    if unique_labels > expected_classes:
        problems.append(f"unique labels {unique_labels}>classes {expected_classes}")
    if indices.numel() == 0:
        problems.append("empty incidence")
    else:
        node_min = int(indices[0].min())
        node_max = int(indices[0].max())
        edge_min = int(indices[1].min())
        edge_max = int(indices[1].max())
        if node_min < 0 or node_max >= num_nodes:
            problems.append(f"node incidence [{node_min},{node_max}] outside {num_nodes}")
        if edge_min < 0 or edge_max >= num_hyperedges:
            problems.append(f"edge incidence [{edge_min},{edge_max}] outside {num_hyperedges}")

    summary = (
        f"{name}: raw={resolved} x={tuple(data.x.shape)} labels=[{label_min},{label_max}] "
        f"classes={expected_classes} hyperedges={num_hyperedges} incidences={indices.size(1)}"
    )
    if problems:
        return False, summary + " :: " + "; ".join(problems)
    return True, summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("datasets", nargs="+")
    args = parser.parse_args()

    hypergraph_io = _load_hypergraph_io()
    failed = False
    for dataset in args.datasets:
        ok, message = check_dataset(dataset.removeprefix("hypergraph/"), hypergraph_io)
        print(("OK " if ok else "FAIL ") + message)
        failed = failed or not ok
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
