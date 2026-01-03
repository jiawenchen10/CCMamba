"""HyperGat Layer."""

import torch
import torch.nn as nn
from topomodelx.nn.hypergraph.hypergat_layer import HyperGATLayer


class HyperGAT(torch.nn.Module):
    """Neural network implementation of Template for hypergraph classification [1]_.

    Parameters
    ----------
    in_channels : int
        Dimension of the input features.
    hidden_channels : int
        Dimension of the hidden features.
    n_layers : int, default = 2
        Amount of message passing layers.
    layer_drop : float, default = 0.2
        Dropout rate for the hidden features.
    **kwargs : optional
        Additional arguments for the inner layers.

    References
    ----------
    .. [1] Ding, Wang, Li, Li and Huan Liu.
        EMNLP, 2020.
        https://aclanthology.org/2020.emnlp-main.399.pdf
    """

    def __init__(
        self,
        in_channels,
        hidden_channels,
        n_layers=2,
        layer_drop=0.2,
        **kwargs,
    ):
        super().__init__()

        self.layers = torch.nn.ModuleList(
            HyperGATLayer(
                in_channels=in_channels if i == 0 else hidden_channels,
                hidden_channels=hidden_channels,
                **kwargs,
            )
            for i in range(n_layers)
        )
        self.layer_drop = torch.nn.Dropout(layer_drop)

    def forward(self, x_0, incidence_1):
        """Forward computation through layers, then linear layer, then global max pooling.

        Parameters
        ----------
        x_0 : torch.Tensor, shape = (n_nodes, channels_nodes)
            Node features.
        incidence_1 : torch.Tensor, shape = (n_nodes, n_edges)
            Boundary matrix of rank 1.

        Returns
        -------
        x_0 : torch.Tensor
            Output node features.
        x_1 : torch.Tensor
            Output hyperedge features.
        """
        for layer in self.layers:
            x_0, x_1 = layer.forward(x_0, incidence_1)
            x_0 = self.layer_drop(x_0)

        return x_0, x_1





 

class MultiHeadHyperGATLayer(nn.Module):
    """
    Multi-head version of HyperGATLayer.

    每个 head 是一个独立的 HyperGATLayer，
    多头并行后在特征维度 concat，再映射回 hidden_channels。

    接口保持一致：
        forward(x_0, incidence_1) -> (x_0, x_1)
    """

    def __init__(
        self,
        in_channels,
        hidden_channels,
        num_heads=4,
        **kwargs,
    ):
        super().__init__()

        assert hidden_channels % num_heads == 0, \
            "hidden_channels 必须能被 num_heads 整除"

        self.num_heads = num_heads
        self.head_hidden = hidden_channels // num_heads

        # 每个 head 一个 HyperGATLayer
        self.heads = nn.ModuleList([
            HyperGATLayer(
                in_channels=in_channels,
                hidden_channels=self.head_hidden,
                **kwargs,
            )
            for _ in range(num_heads)
        ])

        # 拼接后映射回 hidden_channels（对外接口不变）
        self.proj_0 = nn.Linear(hidden_channels, hidden_channels)
        self.proj_1 = nn.Linear(hidden_channels, hidden_channels)

    def forward(self, x_0, incidence_1):
        x0_list, x1_list = [], []

        for head in self.heads:
            x0_h, x1_h = head(x_0, incidence_1)
            x0_list.append(x0_h)
            x1_list.append(x1_h)

        # concat 多头
        x0_cat = torch.cat(x0_list, dim=-1)  # [N, H * Dh]
        x1_cat = torch.cat(x1_list, dim=-1)  # [E, H * Dh]

        # 映射回 hidden_channels
        x0_out = self.proj_0(x0_cat)
        x1_out = self.proj_1(x1_cat)

        return x0_out, x1_out





class MultiHeadHyperGAT(nn.Module):
    """
    Multi-head HyperGAT network.
    Drop-in replacement for HyperGAT.
    """

    def __init__(
        self,
        in_channels,
        hidden_channels,
        n_layers=2,
        layer_drop=0.2,
        num_heads=4,
        **kwargs,
    ):
        super().__init__()

        self.layers = nn.ModuleList(
            MultiHeadHyperGATLayer(
                in_channels=in_channels if i == 0 else hidden_channels,
                hidden_channels=hidden_channels,
                num_heads=num_heads,
                **kwargs,
            )
            for i in range(n_layers)
        )

        self.layer_drop = nn.Dropout(layer_drop)

    def forward(self, x_0, incidence_1):
        for layer in self.layers:
            x_0, x_1 = layer(x_0, incidence_1)
            x_0 = self.layer_drop(x_0)
        return x_0, x_1
