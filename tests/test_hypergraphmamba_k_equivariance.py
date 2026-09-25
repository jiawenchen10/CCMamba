import torch

from models.nn.hypergraph.hypergraphmamba_k import HypergraphMambaK


def _permutation_inverse(permutation):
    inverse = torch.empty_like(permutation)
    inverse[permutation] = torch.arange(permutation.numel())
    return inverse


def test_hypergraphmamba_k_is_node_and_hyperedge_permutation_equivariant():
    torch.manual_seed(7)
    model = HypergraphMambaK(
        in_channels=5,
        out_channels=7,
        hidden_dim=7,
        n_layers=2,
        dropout=0.0,
        kernel_dim=6,
        structural_hidden=12,
    ).eval()

    x = torch.randn(6, 5)
    indices = torch.tensor(
        [[0, 1, 2, 2, 3, 4, 5, 0], [0, 0, 0, 1, 1, 2, 2, 2]]
    )
    values = torch.ones(indices.size(1))
    incidence = torch.sparse_coo_tensor(indices, values, (6, 3)).coalesce()

    node_out, edge_out = model(x, incidence)

    node_perm = torch.tensor([4, 1, 5, 0, 3, 2])
    edge_perm = torch.tensor([2, 0, 1])
    node_inverse = _permutation_inverse(node_perm)
    edge_inverse = _permutation_inverse(edge_perm)
    permuted_indices = torch.stack(
        [node_inverse[indices[0]], edge_inverse[indices[1]]], dim=0
    )
    permuted_incidence = torch.sparse_coo_tensor(
        permuted_indices, values, (6, 3)
    ).coalesce()

    permuted_node_out, permuted_edge_out = model(x[node_perm], permuted_incidence)

    torch.testing.assert_close(permuted_node_out, node_out[node_perm])
    torch.testing.assert_close(permuted_edge_out, edge_out[edge_perm])


def test_hypergraphmamba_k_sparse_and_dense_incidence_agree():
    torch.manual_seed(11)
    model = HypergraphMambaK(
        in_channels=4,
        out_channels=6,
        hidden_dim=6,
        n_layers=1,
        dropout=0.0,
    ).eval()
    x = torch.randn(5, 4)
    dense = torch.tensor(
        [[1.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0],
         [0.0, 1.0, 1.0], [0.0, 0.0, 1.0]]
    )
    sparse = dense.to_sparse().coalesce()

    sparse_out = model(x, sparse)
    dense_out = model(x, dense)
    torch.testing.assert_close(sparse_out[0], dense_out[0])
    torch.testing.assert_close(sparse_out[1], dense_out[1])


if __name__ == "__main__":
    test_hypergraphmamba_k_is_node_and_hyperedge_permutation_equivariant()
    test_hypergraphmamba_k_sparse_and_dense_incidence_agree()
    print("2 hypergraph CCMamba-K equivariance tests passed")
