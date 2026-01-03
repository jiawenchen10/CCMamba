import torch
import torch.nn as nn
from topomodelx.nn.simplicial.san_layer import SANLayer


class MultiHeadSANLayer(nn.Module):
    """
    Multi-head version of SANLayer.

    Each head is a full SANLayer.
    Outputs are concatenated and projected back.

    Interface:
        forward(x, lap_up, lap_down, projection_mat) -> x
    """

    def __init__(
        self,
        in_channels,
        out_channels,
        n_filters=2,
        num_heads=4,
    ):
        super().__init__()

        assert out_channels % num_heads == 0, \
            "out_channels must be divisible by num_heads"

        self.num_heads = num_heads
        self.head_out = out_channels // num_heads

        # 每个 head 一个 SANLayer
        self.heads = nn.ModuleList([
            SANLayer(
                in_channels=in_channels,
                out_channels=self.head_out,
                n_filters=n_filters,
            )
            for _ in range(num_heads)
        ])

        # 拼接后投影回 out_channels
        self.proj = nn.Linear(out_channels, out_channels)

    def forward(self, x, laplacian_up, laplacian_down, projection_mat):
        """
        x: (n_edges, in_channels)
        """
        outs = []

        for head in self.heads:
            h = head(x, laplacian_up, laplacian_down, projection_mat)
            outs.append(h)

        # concat 多头
        x_cat = torch.cat(outs, dim=-1)  # (n_edges, out_channels)

        # 投影回 out_channels
        return self.proj(x_cat)


class MultiHeadSAN(nn.Module):
    """
    Multi-head Simplicial Attention Network (SAN).

    Drop-in replacement for SAN.
    """

    def __init__(
        self,
        in_channels,
        hidden_channels,
        out_channels=None,
        n_filters=2,
        order_harmonic=5,
        epsilon_harmonic=1e-1,
        n_layers=2,
        num_heads=4,
    ):
        super().__init__()

        self.in_channels = in_channels
        self.hidden_channels = hidden_channels
        self.out_channels = (
            out_channels if out_channels is not None else hidden_channels
        )
        self.n_filters = n_filters
        self.order_harmonic = order_harmonic
        self.epsilon_harmonic = epsilon_harmonic

        layers = []

        if n_layers == 1:
            layers.append(
                MultiHeadSANLayer(
                    in_channels=self.in_channels,
                    out_channels=self.out_channels,
                    n_filters=self.n_filters,
                    num_heads=num_heads,
                )
            )
        else:
            layers.append(
                MultiHeadSANLayer(
                    in_channels=self.in_channels,
                    out_channels=self.hidden_channels,
                    n_filters=self.n_filters,
                    num_heads=num_heads,
                )
            )
            for _ in range(n_layers - 2):
                layers.append(
                    MultiHeadSANLayer(
                        in_channels=self.hidden_channels,
                        out_channels=self.hidden_channels,
                        n_filters=self.n_filters,
                        num_heads=num_heads,
                    )
                )
            layers.append(
                MultiHeadSANLayer(
                    in_channels=self.hidden_channels,
                    out_channels=self.out_channels,
                    n_filters=self.n_filters,
                    num_heads=num_heads,
                )
            )

        self.layers = nn.ModuleList(layers)

    def compute_projection_matrix(self, laplacian):
        eye = torch.eye(laplacian.shape[0], device=laplacian.device)
        projection_mat = eye - self.epsilon_harmonic * laplacian
        return torch.linalg.matrix_power(
            projection_mat, self.order_harmonic
        )

    def forward(self, x, laplacian_up, laplacian_down):
        """
        x: (n_edges, in_channels)
        """
        laplacian = laplacian_up + laplacian_down
        projection_mat = self.compute_projection_matrix(laplacian)

        for layer in self.layers:
            x = layer(x, laplacian_up, laplacian_down, projection_mat)

        return x

