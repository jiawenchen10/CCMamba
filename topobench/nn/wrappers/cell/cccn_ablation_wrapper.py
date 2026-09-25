"""Ablation-only wrapper for cellular CCMamba experiments."""

import torch
import torch.nn as nn

from topobench.nn.wrappers.base import AbstractWrapper


class AblationCCCNWrapper(AbstractWrapper):
    """CCCN wrapper with an optional rank-1 to rank-0 fusion ablation."""

    def __init__(self, backbone, disable_inter_rank=False, **kwargs):
        super().__init__(backbone, **kwargs)
        self.disable_inter_rank = disable_inter_rank
        out_channels = kwargs["out_channels"]
        self.rank0_replacement = nn.Sequential(
            nn.LayerNorm(out_channels),
            nn.Linear(out_channels, out_channels * 2),
            nn.GELU(),
            nn.Linear(out_channels * 2, out_channels),
        )

    def forward(self, batch):
        x_1 = self.backbone(
            batch.x_1,
            batch.down_laplacian_1.coalesce(),
            batch.up_laplacian_1.coalesce(),
        )

        model_out = {"labels": batch.y, "batch_0": batch.batch_0}
        model_out["x_1"] = x_1
        if self.disable_inter_rank:
            model_out["x_0"] = self.rank0_replacement(batch.x_0)
        else:
            model_out["x_0"] = torch.sparse.mm(batch.incidence_1, x_1)
        return model_out
