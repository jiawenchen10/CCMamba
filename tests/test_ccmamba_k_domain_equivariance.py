import importlib.util
import sys
import types
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[1]


def _load_domain_module(domain, filename):
    package_name = f"models.nn.{domain}"
    if package_name not in sys.modules:
        package = types.ModuleType(package_name)
        package.__path__ = [str(ROOT / "models" / "nn" / domain)]
        sys.modules[package_name] = package
    module_name = f"{package_name}.{filename}"
    spec = importlib.util.spec_from_file_location(
        module_name, ROOT / "models" / "nn" / domain / f"{filename}.py"
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


CCMambaK = _load_domain_module("cell", "ccmamba_k").CCMambaK
GMambaK = _load_domain_module("graph", "graph_mamba_k").GMambaK
SMambaK = _load_domain_module("simplicial", "smamba_k").SMambaK


def _inverse(permutation):
    inverse = torch.empty_like(permutation)
    inverse[permutation] = torch.arange(permutation.numel())
    return inverse


def _permute_square(matrix, permutation):
    return matrix[permutation][:, permutation]


def test_graph_k_is_permutation_equivariant():
    torch.manual_seed(3)
    model = GMambaK(5, 7, num_layers=2, dropout=0.0, kernel_dim=6).eval()
    x = torch.randn(6, 5)
    edge_index = torch.tensor(
        [[0, 1, 1, 2, 2, 3, 4, 5], [1, 0, 2, 1, 3, 2, 5, 4]]
    )
    expected = model(x, edge_index)

    permutation = torch.tensor([4, 1, 5, 0, 3, 2])
    inverse = _inverse(permutation)
    actual = model(x[permutation], inverse[edge_index])
    torch.testing.assert_close(actual, expected[permutation])


def test_cellular_k_is_permutation_equivariant():
    torch.manual_seed(5)
    model = CCMambaK(6, n_layers=2, dropout=0.0, kernel_dim=5).eval()
    x = torch.randn(7, 6)
    adjacency = torch.tensor(
        [[0., 1., 0., 0., 0., 0., 1.],
         [1., 0., 1., 0., 0., 0., 0.],
         [0., 1., 0., 1., 0., 0., 0.],
         [0., 0., 1., 0., 1., 0., 0.],
         [0., 0., 0., 1., 0., 1., 0.],
         [0., 0., 0., 0., 1., 0., 1.],
         [1., 0., 0., 0., 0., 1., 0.]]
    )
    laplacian = torch.diag(adjacency.sum(1)) - adjacency
    expected = model(x, Ld=laplacian, Lu=adjacency)

    permutation = torch.tensor([5, 1, 6, 0, 3, 2, 4])
    actual = model(
        x[permutation],
        Ld=_permute_square(laplacian, permutation),
        Lu=_permute_square(adjacency, permutation),
    )
    torch.testing.assert_close(actual, expected[permutation])


def test_simplicial_k_is_rankwise_permutation_equivariant():
    torch.manual_seed(9)
    model = SMambaK(
        in_channels_all=[4, 4, 4],
        hidden_channels_all=[4, 4, 4],
        conv_order=1,
        sc_order=2,
        n_layers=1,
        dropout=0.0,
        max_drop_path=0.0,
        kernel_dim=3,
        structural_hidden=8,
    ).eval()
    features = [torch.randn(5, 4), torch.randn(6, 4), torch.randn(2, 4)]
    b1 = torch.tensor(
        [[1., 0., 0., 0., 1., 0.], [1., 1., 0., 0., 0., 0.],
         [0., 1., 1., 0., 0., 0.], [0., 0., 1., 1., 0., 1.],
         [0., 0., 0., 1., 1., 1.]]
    )
    b2 = torch.tensor(
        [[1., 0.], [1., 0.], [1., 0.], [0., 1.], [0., 1.], [0., 1.]]
    )
    laplacians = [
        b1 @ b1.t(), b1.t() @ b1, b2 @ b2.t(), b2.t() @ b2
    ]
    expected = model(features, (b1, b2), laplacians)

    p0 = torch.tensor([3, 1, 4, 0, 2])
    p1 = torch.tensor([4, 1, 5, 0, 3, 2])
    p2 = torch.tensor([1, 0])
    permuted_features = [features[0][p0], features[1][p1], features[2][p2]]
    permuted_b1 = b1[p0][:, p1]
    permuted_b2 = b2[p1][:, p2]
    permuted_laplacians = [
        _permute_square(laplacians[0], p0),
        _permute_square(laplacians[1], p1),
        _permute_square(laplacians[2], p1),
        _permute_square(laplacians[3], p2),
    ]
    actual = model(permuted_features, (permuted_b1, permuted_b2), permuted_laplacians)

    torch.testing.assert_close(actual["rank_0"], expected["rank_0"][p0])
    torch.testing.assert_close(actual["rank_1"], expected["rank_1"][p1])
    torch.testing.assert_close(actual["rank_2"], expected["rank_2"][p2])


if __name__ == "__main__":
    test_graph_k_is_permutation_equivariant()
    test_cellular_k_is_permutation_equivariant()
    test_simplicial_k_is_rankwise_permutation_equivariant()
    print("3 graph/cellular/simplicial CCMamba-K equivariance tests passed")
