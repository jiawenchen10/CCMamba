"""Ablation-only wrapper for hypergraph CCMamba experiments."""

from topobench.nn.wrappers.base import AbstractWrapper


class AblationHypergraphWrapper(AbstractWrapper):
    """Hypergraph wrapper with residuals controlled from the copied backbone."""

    def forward(self, batch):
        x_0, x_1 = self.backbone(batch.x_0, batch.incidence_hyperedges)
        model_out = {"labels": batch.y, "batch_0": batch.batch_0}
        model_out["x_0"] = x_0
        model_out["hyperedge"] = x_1
        return model_out
