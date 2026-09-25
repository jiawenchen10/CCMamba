"""Ablation-only wrapper for simplicial CCMamba experiments."""

from topobench.nn.wrappers.base import AbstractWrapper


class AblationSCCNWrapper(AbstractWrapper):
    """SCCN wrapper with optional removal of rank coupling at readout time."""

    def __init__(self, backbone, disable_inter_rank=False, **kwargs):
        super().__init__(backbone, **kwargs)
        self.disable_inter_rank = disable_inter_rank

    def forward(self, batch):
        max_rank = self.backbone.layers[0].max_rank
        features = {f"rank_{rank}": batch[f"x_{rank}"] for rank in range(max_rank + 1)}
        incidences = {f"rank_{rank}": batch[f"incidence_{rank}"] for rank in range(1, max_rank + 1)}
        adjacencies = {f"rank_{rank}": batch[f"hodge_laplacian_{rank}"] for rank in range(max_rank + 1)}
        output = self.backbone(features, incidences, adjacencies)

        model_out = {"labels": batch.y, "batch_0": batch.batch_0}
        if len(output) == 3:
            model_out["x_2"] = output["rank_2"]
        if len(output) >= 2:
            model_out["x_1"] = output["rank_1"]
        model_out["x_0"] = output["rank_0"]
        return model_out
