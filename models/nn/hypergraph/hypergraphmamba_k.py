import torch
import torch.nn as nn
from mamba_ssm import Mamba

from models.nn.kernel_structural import KernelStructuralMix


class HypergraphMambaKLayer(nn.Module):
    def __init__(
        self,
        in_channels,
        out_channels,
        d_state=16,
        expand=2,
        dropout=0.1,
        residual=True,
        kernel_dim=None,
        structural_hidden=64,
        residual_scale=0.5,
        aggregate_mode="unnormalized",
        feature_map="elu_plus_one",
        use_layernorm=True,
    ):
        super().__init__()
        self.linear_in = nn.Linear(in_channels, out_channels)
        self.node_to_edge = KernelStructuralMix(
            out_channels,
            kernel_dim=kernel_dim,
            structural_hidden=structural_hidden,
            dropout=dropout,
            residual_scale=residual_scale,
            aggregate_mode=aggregate_mode,
            feature_map=feature_map,
            use_layernorm=use_layernorm,
        )
        self.edge_to_node = KernelStructuralMix(
            out_channels,
            kernel_dim=kernel_dim,
            structural_hidden=structural_hidden,
            dropout=dropout,
            residual_scale=residual_scale,
            aggregate_mode=aggregate_mode,
            feature_map=feature_map,
            use_layernorm=use_layernorm,
        )
        self.mamba_fwd = Mamba(d_model=out_channels, d_state=d_state, expand=expand)
        self.mamba_bwd = Mamba(d_model=out_channels, d_state=d_state, expand=expand)
        self.fuse = nn.Linear(2 * out_channels, out_channels)
        self.norm = nn.LayerNorm(out_channels) if use_layernorm else nn.Identity()
        self.ffn = nn.Sequential(
            nn.Linear(out_channels, 2 * out_channels),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(2 * out_channels, out_channels),
            nn.Dropout(dropout),
        )
        self.dropout = nn.Dropout(dropout)
        self.residual = residual
        self.residual_scale = residual_scale

    @staticmethod
    def _to_edge_index(edge_index):
        if not isinstance(edge_index, torch.Tensor):
            edge_index = edge_index.coalesce().indices()
        elif edge_index.is_sparse:
            edge_index = edge_index.coalesce().indices()
        elif edge_index.is_sparse_csr:
            edge_index = edge_index.to_sparse_coo().coalesce().indices()
        return edge_index.long()

    def forward(
        self,
        x,
        edge_index,
        edge_attr=None,
        edge_weight=None,
        edge_x=None,
        num_nodes=None,
        num_edges=None,
        edge_seed_scale=None,
    ):
        edge_index = self._to_edge_index(edge_index).to(x.device)
        node_idx, hyper_idx = edge_index[0], edge_index[1]
        num_nodes = num_nodes or x.size(0)
        num_edges = num_edges or (int(hyper_idx.max().item()) + 1 if hyper_idx.numel() else 0)

        x_in = self.linear_in(x)
        if num_edges == 0:
            edge_hidden = x_in.new_zeros((0, x_in.size(-1)))
            return self.dropout(self.norm(x_in)), edge_hidden

        if edge_x is None:
            edge_seed = x_in.new_zeros((num_edges, x_in.size(-1)))
        else:
            edge_seed = self.linear_in(edge_x)
            if edge_seed_scale is not None:
                # Gate after projection so its bias cannot alter the zero-gate baseline.
                edge_seed = edge_seed_scale * edge_seed
        all_x = torch.cat([x_in, edge_seed], dim=0)
        incidence_to_edge = torch.stack([hyper_idx + num_nodes, node_idx], dim=0)
        weight = edge_weight if edge_weight is not None else edge_attr
        edge_update = self.node_to_edge(all_x, incidence_to_edge, weight)[num_nodes:]

        seq = self.norm(edge_update).unsqueeze(0)
        y_fwd = self.mamba_fwd(seq)
        y_bwd = torch.flip(self.mamba_bwd(torch.flip(seq, dims=[1])), dims=[1])
        edge_hidden = edge_update + self.dropout(
            self.fuse(torch.cat([y_fwd, y_bwd], dim=-1)).squeeze(0)
        )
        edge_hidden = edge_hidden + self.ffn(self.norm(edge_hidden))

        all_x = torch.cat([x_in, edge_hidden], dim=0)
        incidence_to_node = torch.stack([node_idx, hyper_idx + num_nodes], dim=0)
        node_update = self.edge_to_node(all_x, incidence_to_node, weight)[:num_nodes]
        if self.residual and node_update.shape == x_in.shape:
            node_update = node_update + x_in
        return self.dropout(self.norm(node_update)), self.dropout(self.norm(edge_hidden))


class HypergraphMambaK(nn.Module):
    def __init__(
        self,
        in_channels,
        out_channels,
        hidden_dim=128,
        num_heads=1,
        n_layers=1,
        d_state=16,
        expand=2,
        dropout=0.1,
        norm="layer",
        residual=True,
        ffn_mult=4,
        bidirectional=True,
        kernel_dim=None,
        structural_hidden=64,
        residual_scale=0.5,
        aggregate_mode="unnormalized",
        feature_map="elu_plus_one",
        use_layernorm=True,
    ):
        super().__init__()
        self.layers = nn.ModuleList()
        self.norms = nn.ModuleList()
        for layer_idx in range(n_layers):
            self.layers.append(
                HypergraphMambaKLayer(
                    in_channels if layer_idx == 0 else hidden_dim,
                    hidden_dim,
                    d_state=d_state,
                    expand=expand,
                    dropout=dropout,
                    residual=residual,
                    kernel_dim=kernel_dim,
                    structural_hidden=structural_hidden,
                    residual_scale=residual_scale,
                    aggregate_mode=aggregate_mode,
                    feature_map=feature_map,
                    use_layernorm=use_layernorm,
                )
            )
            if norm == "batch":
                self.norms.append(nn.BatchNorm1d(hidden_dim))
            elif norm == "layer" and use_layernorm:
                self.norms.append(nn.LayerNorm(hidden_dim))
            else:
                self.norms.append(nn.Identity())
        self.out_proj = nn.Linear(hidden_dim, out_channels)

    def forward(
        self,
        x,
        edge_index,
        edge_attr=None,
        edge_weight=None,
        x_hyperedge=None,
        num_nodes=None,
        num_edges=None,
        hyperedge_seed_scale=None,
    ):
        hyperedge = x_hyperedge
        for layer_idx, layer in enumerate(self.layers):
            x, hyperedge = layer(
                x,
                edge_index,
                edge_attr=edge_attr,
                edge_weight=edge_weight,
                edge_x=hyperedge,
                edge_seed_scale=hyperedge_seed_scale if layer_idx == 0 else None,
                num_nodes=num_nodes,
                num_edges=num_edges,
            )
            x = self.norms[layer_idx](x)
            if hyperedge is not None and hyperedge.numel() > 0:
                hyperedge = self.norms[layer_idx](hyperedge)
        x_0 = self.out_proj(x)
        x_1 = self.out_proj(hyperedge) if hyperedge is not None else None
        return x_0, x_1
