import torch
from mamba_ssm import Mamba
from torch_geometric.utils import to_dense_batch

from models.nn.kernel_structural import KernelStructuralMix
from models.nn.combinatorial.topossm import TopoTuneMamba


class KernelStructuralRouteMamba(torch.nn.Module):
    """Route block for CCMamba-K.

    The route update follows the kernel structural layer in the manuscript:
    each destination cell receives a query-contracted value response together
    with the uncontracted neighbourhood mass vector z.  The result is projected
    back to the hidden dimension and then mixed by a bidirectional Mamba block.
    """

    def __init__(
        self,
        channels,
        kernel_dim=None,
        d_state=16,
        d_conv=4,
        expand=2,
        dropout=0.0,
        use_edge_attr=False,
        structural_hidden=64,
        residual_scale=0.5,
        aggregate_mode="unnormalized",
        feature_map="elu_plus_one",
        use_layernorm=True,
    ):
        super().__init__()
        self.channels = channels
        self.kernel_dim = kernel_dim or channels
        self.use_edge_attr = use_edge_attr
        self.residual_scale = residual_scale

        self.kernel_mix = KernelStructuralMix(
            channels,
            kernel_dim=kernel_dim,
            structural_hidden=structural_hidden,
            dropout=dropout,
            residual_scale=residual_scale,
            aggregate_mode=aggregate_mode,
            feature_map=feature_map,
            use_layernorm=use_layernorm,
        )
        self.kernel_dropout = torch.nn.Dropout(dropout)

        self.norm_mamba = torch.nn.LayerNorm(channels) if use_layernorm else torch.nn.Identity()
        self.mamba_fwd = Mamba(
            d_model=channels,
            d_state=d_state,
            d_conv=d_conv,
            expand=expand,
        )
        self.mamba_bwd = Mamba(
            d_model=channels,
            d_state=d_state,
            d_conv=d_conv,
            expand=expand,
        )
        self.bi_proj = torch.nn.Sequential(
            torch.nn.Linear(2 * channels, channels),
            torch.nn.Dropout(dropout),
        )

        self.norm_ffn = torch.nn.LayerNorm(channels) if use_layernorm else torch.nn.Identity()
        self.ffn = torch.nn.Sequential(
            torch.nn.Linear(channels, 2 * channels),
            torch.nn.GELU(),
            torch.nn.Dropout(dropout),
            torch.nn.Linear(2 * channels, channels),
            torch.nn.Dropout(dropout),
        )

    @staticmethod
    def _reverse_valid_tokens(x_dense, mask):
        x_rev = x_dense.clone()
        lengths = mask.sum(dim=1)
        for batch_idx in range(x_dense.size(0)):
            length = int(lengths[batch_idx].item())
            if length > 0:
                x_rev[batch_idx, :length] = torch.flip(
                    x_dense[batch_idx, :length], dims=[0]
                )
        return x_rev

    def kernel_structural_update(self, x, edge_index, edge_attr=None):
        return self.kernel_mix(x, edge_index, edge_attr)

    def forward(self, x, edge_index, batch, edge_attr=None):
        if x.size(0) <= 1:
            return x

        kernel_update = self.kernel_structural_update(x, edge_index, edge_attr)
        x = x + self.residual_scale * self.kernel_dropout(kernel_update)

        x_dense, mask = to_dense_batch(x, batch)
        x_dense_norm = self.norm_mamba(x_dense)

        y_fwd = self.mamba_fwd(x_dense_norm)
        x_rev = self._reverse_valid_tokens(x_dense_norm, mask)
        y_bwd_rev = self.mamba_bwd(x_rev)
        y_bwd = self._reverse_valid_tokens(y_bwd_rev, mask)

        x_dense = x_dense + self.bi_proj(torch.cat([y_fwd, y_bwd], dim=-1))
        x_dense = x_dense + self.ffn(self.norm_ffn(x_dense))
        return x_dense[mask]


class CCMambaK(TopoTuneMamba):
    """Kernel structural CCMamba for combinatorial complexes."""

    def __init__(
        self,
        hidden_channels,
        neighborhoods,
        layers,
        use_edge_attr,
        activation,
        d_state=16,
        d_conv=4,
        expand=2,
        dropout=0.0,
        route_fusion="sum",
        residual_update=True,
        kernel_dim=None,
        structural_hidden=64,
        residual_scale=0.5,
        aggregate_mode="unnormalized",
        feature_map="elu_plus_one",
        use_layernorm=True,
    ):
        super().__init__(
            hidden_channels=hidden_channels,
            neighborhoods=neighborhoods,
            layers=layers,
            use_edge_attr=use_edge_attr,
            activation=activation,
            d_state=d_state,
            d_conv=d_conv,
            expand=expand,
            dropout=dropout,
            route_fusion=route_fusion,
            residual_update=residual_update,
        )

        num_routes = len(self.routes)
        self.graph_routes = torch.nn.ModuleList()
        for _ in range(self.layers):
            layer_routes = torch.nn.ModuleList()
            for _ in range(num_routes):
                layer_routes.append(
                    KernelStructuralRouteMamba(
                        channels=hidden_channels,
                        kernel_dim=kernel_dim,
                        d_state=d_state,
                        d_conv=d_conv,
                        expand=expand,
                        dropout=dropout,
                        use_edge_attr=use_edge_attr,
                        structural_hidden=structural_hidden,
                        residual_scale=residual_scale,
                        aggregate_mode=aggregate_mode,
                        feature_map=feature_map,
                        use_layernorm=use_layernorm,
                    )
                )
            self.graph_routes.append(layer_routes)
