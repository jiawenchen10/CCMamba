import torch.nn as nn

from models.nn.rank_gin_prefix import RankGINPrefix, sparse_to_edge_index, validate_gin_ranks
from models.nn.simplicial.smamba_k import SMambaK


class GINSMambaK(nn.Module):
    def __init__(
        self,
        in_channels_all,
        hidden_channels_all,
        conv_order,
        sc_order,
        gin_ranks="02",
        gin_layers=1,
        gin_dropout=0.0,
        gin_eps=0.0,
        gin_train_eps=True,
        gin_residual=True,
        **kwargs,
    ):
        super().__init__()
        self.gin_ranks = validate_gin_ranks(gin_ranks, "012")
        self.rank0_gin = RankGINPrefix(
            in_channels_all[0], gin_layers, gin_dropout, gin_eps, gin_train_eps, gin_residual
        )
        self.rank1_gin = RankGINPrefix(
            in_channels_all[1], gin_layers, gin_dropout, gin_eps, gin_train_eps, gin_residual
        )
        self.rank2_gin = RankGINPrefix(
            in_channels_all[2], gin_layers, gin_dropout, gin_eps, gin_train_eps, gin_residual
        )
        self.smamba_k = SMambaK(
            in_channels_all=in_channels_all,
            hidden_channels_all=hidden_channels_all,
            conv_order=conv_order,
            sc_order=sc_order,
            **kwargs,
        )
        self.layers = self.smamba_k.layers

    def forward(self, features, incidences=None, adjacencies=None):
        x_all, laplacian_all, incidence_all = self.smamba_k._parse_wrapper_inputs(
            features, incidences, adjacencies
        )
        x_0, x_1, x_2 = x_all
        L0, L1d, L1u, L2 = laplacian_all

        if "0" in self.gin_ranks:
            x_0 = self.rank0_gin(x_0, sparse_to_edge_index(L0, device=x_0.device))
        if "1" in self.gin_ranks:
            x_1 = self.rank1_gin(x_1, sparse_to_edge_index(L1d, device=x_1.device))
        if "2" in self.gin_ranks:
            x_2 = self.rank2_gin(x_2, sparse_to_edge_index(L2, device=x_2.device))

        return self.smamba_k(
            {"rank_0": x_0, "rank_1": x_1, "rank_2": x_2},
            {"rank_1": incidence_all[0], "rank_2": incidence_all[1]},
            {"rank_0": L0, "rank_1": {"down": L1d, "up": L1u}, "rank_2": L2},
        )
