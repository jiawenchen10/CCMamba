"""Wrapper for GIN-prefixed hypergraph CCMamba-K models."""

from topobench.nn.wrappers.base import AbstractWrapper


class GINHypergraphWrapper(AbstractWrapper):
    def forward(self, batch):
        x_0, x_1 = self.backbone(
            batch.x_0,
            batch.incidence_hyperedges,
            x_hyperedge=getattr(batch, "x_1", None),
        )
        model_out = {"labels": batch.y, "batch_0": batch.batch_0}
        model_out["x_0"] = x_0
        model_out["hyperedge"] = x_1
        return model_out
