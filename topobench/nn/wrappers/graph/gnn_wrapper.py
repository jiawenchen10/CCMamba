"""Wrapper for the GNN models."""

from topobench.nn.wrappers.base import AbstractWrapper


class GNNWrapper(AbstractWrapper):
    r"""Wrapper for the GNN models.

    This wrapper defines the forward pass of the model. The GNN models return
    the embeddings of the cells of rank 0.
    """

    def forward(self, batch):
        r"""Forward pass for the GNN wrapper.

        Parameters
        ----------
        batch : torch_geometric.data.Data
            Batch object containing the batched data.

        Returns
        -------
        dict
            Dictionary containing the updated model output.
        """

        kwargs = {"edge_weight": batch.get("edge_weight", None)}
        if getattr(self.backbone, "supports_edge_attr", False):
            kwargs["edge_attr"] = batch.get("edge_attr", None)
        if getattr(self.backbone, "supports_batch", False):
            kwargs["batch"] = batch.get("batch_0", None)

        x_0 = self.backbone(batch.x_0, batch.edge_index, **kwargs)

        model_out = {"labels": batch.y, "batch_0": batch.batch_0}
        model_out["x_0"] = x_0

        return model_out
