"""Ablation-only graph wrapper with native graph fallbacks."""

from topobench.nn.wrappers.base import AbstractWrapper


class AblationGNNWrapper(AbstractWrapper):
    def forward(self, batch):
        x_0 = getattr(batch, "x_0", None)
        if x_0 is None:
            x_0 = batch.x

        batch_0 = getattr(batch, "batch_0", None)
        if batch_0 is None:
            batch_0 = batch.batch

        x_0 = self.backbone(
            x_0,
            batch.edge_index,
            edge_weight=batch.get("edge_weight", None),
        )

        return {"labels": batch.y, "batch_0": batch_0, "x_0": x_0}
