"""Run with python -m unittest discover -s tests -p test_gin_gated_regression.py."""

import unittest

import torch

from models.nn.rank_gin_prefix import RankGINPrefix, sparse_to_edge_index


class PrefixTests(unittest.TestCase):
    def test_identity_and_gate_gradient(self):
        torch.manual_seed(42)
        prefix = RankGINPrefix(8, num_layers=2, dropout=0.5).train()
        x = torch.randn(5, 8)
        edges = torch.tensor([[0, 1, 2, 3], [1, 2, 3, 4]])
        y = prefix(x, edges)
        torch.testing.assert_close(y, x, rtol=0, atol=0)
        y.sum().backward()
        self.assertTrue(torch.isfinite(prefix.gates.grad).all())
        self.assertTrue((prefix.gates.grad != 0).all())
        with torch.no_grad():
            prefix.gates.fill_(0.1)
        prefix.zero_grad()
        prefix(x, edges).square().sum().backward()
        self.assertGreater(prefix.layers[0].nn[0].weight.grad.abs().sum().item(), 0)

    def test_sparse_explicit_zero_is_not_an_edge(self):
        matrix = torch.sparse_coo_tensor(
            torch.tensor([[0, 0, 1], [0, 1, 0]]), torch.tensor([1., 0., 2.]), (2, 2)
        )
        torch.testing.assert_close(sparse_to_edge_index(matrix), torch.tensor([[1], [0]]))


@unittest.skipUnless(torch.cuda.is_available(), "Mamba requires CUDA")
class BackboneTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.x = [torch.randn(n, 8, device="cuda") for n in (3, 3, 1)]
        b1 = torch.tensor([[1., 0., 1.], [1., 1., 0.], [0., 1., 1.]], device="cuda")
        b2 = torch.ones(3, 1, device="cuda")
        self.b1, self.b2 = b1.to_sparse(), b2.to_sparse()
        self.laps = [(b1 @ b1.T).to_sparse(), (b1.T @ b1).to_sparse(),
                     (b2 @ b2.T).to_sparse(), (b2.T @ b2).to_sparse()]
        self.edges = torch.tensor([[0, 1, 1, 2, 2, 0], [1, 0, 2, 1, 0, 2]], device="cuda")

    def assert_outputs(self, actual, expected):
        if isinstance(actual, dict):
            for key in actual:
                self.assert_outputs(actual[key], expected[key])
        elif isinstance(actual, (list, tuple)):
            for a, b in zip(actual, expected):
                self.assert_outputs(a, b)
        else:
            torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)

    def test_graph(self):
        from models.nn.graph.gin_gmamba_k import GINGMambaK
        model = GINGMambaK(8, 8, num_layers=2, dropout=0).cuda().eval()
        self.assert_outputs(model(self.x[0], self.edges), model.mamba_k(self.x[0], self.edges))

    def test_cell(self):
        from models.nn.cell.gin_ccmamba_k import GINCCMambaK
        model = GINCCMambaK(8, gin_ranks="01", n_layers=2, dropout=0).cuda().eval()
        actual = model(self.x[0], self.x[1], self.laps[0], self.b1, self.laps[1], self.laps[2])
        self.assert_outputs(actual, model.ccmamba_k(self.x[1], Ld=self.laps[1], Lu=self.laps[2]))
        with self.assertRaises(ValueError):
            GINCCMambaK(8, gin_ranks="02")

    def test_simplicial(self):
        from models.nn.simplicial.gin_smamba_k import GINSMambaK
        model = GINSMambaK([8]*3, [8]*3, conv_order=2, sc_order=2,
                          gin_ranks="012", n_layers=2, dropout=0).cuda().eval()
        inputs = (self.x, (self.b1, self.b2), self.laps)
        self.assert_outputs(model(*inputs), model.smamba_k(*inputs))

    def test_hypergraph(self):
        from models.nn.hypergraph.gin_hypergraphmamba_k import GINHypergraphMambaK
        model = GINHypergraphMambaK(8, 8, hidden_dim=8, gin_ranks="01",
                                   n_layers=2, dropout=0).cuda().eval()
        baseline = model.hypergraph_mamba_k(self.x[0], self.b1)
        self.assert_outputs(model(self.x[0], self.b1), baseline)
        self.assert_outputs(model(self.x[0], self.b1, x_hyperedge=self.x[1]), baseline)
        actual = model(self.x[0], self.b1)
        sum(t.square().sum() for t in actual).backward()
        self.assertTrue(torch.isfinite(model.hyperedge_seed_gate.grad))
        self.assertNotEqual(model.hyperedge_seed_gate.grad.item(), 0)


if __name__ == "__main__":
    unittest.main()
