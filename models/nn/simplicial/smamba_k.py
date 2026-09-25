import torch
from torch import nn
from mamba_ssm import Mamba

from models.nn.kernel_structural import KernelStructuralMix, sparse_matrix_to_edge_index
from models.nn.simplicial.smambas import ResidualMambaUnit, get_ordering_perm


class SCCNNLayerMambaK(nn.Module):
    def __init__(
        self,
        in_channels,
        out_channels,
        conv_order,
        sc_order,
        aggr_norm=False,
        update_func=None,
        node_block=None,
        edge_block=None,
        face_block=None,
        dropout=0.1,
        ordering="canonical",
        kernel_dim=None,
        structural_hidden=64,
        residual_scale=0.5,
        aggregate_mode="unnormalized",
        feature_map="elu_plus_one",
        use_layernorm=True,
    ):
        super().__init__()
        self.out_channels_0, self.out_channels_1, self.out_channels_2 = out_channels
        self.ordering = ordering
        self.dropout = nn.Dropout(dropout)
        self.node_block = node_block
        self.edge_block = edge_block
        self.face_block = face_block
        self.max_rank = 2

        self.ln_0 = nn.LayerNorm(in_channels[0]) if use_layernorm else nn.Identity()
        self.ln_1 = nn.LayerNorm(in_channels[1]) if use_layernorm else nn.Identity()
        self.ln_2 = nn.LayerNorm(in_channels[2]) if use_layernorm else nn.Identity()
        self.pre_0 = nn.Linear(in_channels[0], self.node_block.d_model)
        self.pre_1 = nn.Linear(in_channels[1], self.edge_block.d_model)
        self.pre_2 = nn.Linear(in_channels[2], self.face_block.d_model)
        self.proj_0 = nn.Linear(self.node_block.d_model, self.out_channels_0)
        self.proj_1 = nn.Linear(self.edge_block.d_model, self.out_channels_1)
        self.proj_2 = nn.Linear(self.face_block.d_model, self.out_channels_2)

        self.k0 = KernelStructuralMix(
            self.node_block.d_model,
            kernel_dim=kernel_dim,
            structural_hidden=structural_hidden,
            dropout=dropout,
            residual_scale=residual_scale,
            aggregate_mode=aggregate_mode,
            feature_map=feature_map,
            use_layernorm=use_layernorm,
        )
        self.k1_down = KernelStructuralMix(
            self.edge_block.d_model,
            kernel_dim=kernel_dim,
            structural_hidden=structural_hidden,
            dropout=dropout,
            residual_scale=residual_scale,
            aggregate_mode=aggregate_mode,
            feature_map=feature_map,
            use_layernorm=use_layernorm,
        )
        self.k1_up = KernelStructuralMix(
            self.edge_block.d_model,
            kernel_dim=kernel_dim,
            structural_hidden=structural_hidden,
            dropout=dropout,
            residual_scale=residual_scale,
            aggregate_mode=aggregate_mode,
            feature_map=feature_map,
            use_layernorm=use_layernorm,
        )
        self.k2 = KernelStructuralMix(
            self.face_block.d_model,
            kernel_dim=kernel_dim,
            structural_hidden=structural_hidden,
            dropout=dropout,
            residual_scale=residual_scale,
            aggregate_mode=aggregate_mode,
            feature_map=feature_map,
            use_layernorm=use_layernorm,
        )
        self.residual_scale = residual_scale

    @staticmethod
    def _safe_mm(matrix, x, out_rows=None, out_feats=None):
        if not isinstance(matrix, torch.Tensor):
            rows = out_rows if out_rows is not None else x.shape[0]
            feats = x.shape[1] if x.ndim == 2 else (out_feats or 1)
            return x.new_zeros((rows, feats))
        if matrix.is_sparse or matrix.is_sparse_csr:
            return torch.sparse.mm(matrix, x)
        return matrix @ x

    def _run_block(self, feat_2d, block, matrix):
        if self.ordering == "canonical" or matrix is None:
            return block(self.dropout(feat_2d.unsqueeze(0))).squeeze(0)
        perm, perm_inv = get_ordering_perm(feat_2d, strategy=self.ordering, L_matrix=matrix)
        out = block(self.dropout(feat_2d[perm].unsqueeze(0))).squeeze(0)
        return out[perm_inv]

    def _kernel_from_matrix(self, x, matrix, kernel):
        edge_index, edge_attr = sparse_matrix_to_edge_index(
            matrix, device=x.device, dtype=x.dtype
        )
        if edge_index is None or edge_index.numel() == 0:
            return torch.zeros_like(x)
        return kernel(x, edge_index, edge_attr)

    def forward(self, x_all, laplacian_all, incidence_all):
        x_0, x_1, x_2 = x_all
        b1, b2 = incidence_all
        L0, L1d, L1u, L2 = laplacian_all

        x0 = self.pre_0(self.ln_0(x_0))
        x1 = self.pre_1(self.ln_1(x_1))
        x2 = self.pre_2(self.ln_2(x_2))

        x1_to_0 = self._safe_mm(b1, self.ln_1(x_1), out_rows=x_0.shape[0])
        x0 = x0 + self._kernel_from_matrix(x0, L0, self.k0)
        if isinstance(b1, torch.Tensor) and x1_to_0.shape[-1] == x_0.shape[-1]:
            x0 = x0 + self.pre_0(self.ln_0(x_0 + x1_to_0))

        x1 = x1 + self._kernel_from_matrix(x1, L1d, self.k1_down)
        x1 = x1 + self._kernel_from_matrix(x1, L1u, self.k1_up)
        if isinstance(b2, torch.Tensor):
            x2_to_1 = self._safe_mm(b2, self.ln_2(x_2), out_rows=x_1.shape[0])
            if x2_to_1.shape[-1] == x_1.shape[-1]:
                x1 = x1 + self.pre_1(self.ln_1(x_1 + x2_to_1))

        if x2.numel() > 0:
            x2 = x2 + self._kernel_from_matrix(x2, L2, self.k2)

        node_out = self.proj_0(self._run_block(x0, self.node_block, L0))
        edge_out = self.proj_1(self._run_block(x1, self.edge_block, L1d))
        if x2.numel() == 0:
            face_out = x_2.new_zeros((0, self.out_channels_2))
        else:
            face_out = self.proj_2(self._run_block(x2, self.face_block, L2))
        return node_out, edge_out, face_out


class SMambaK(nn.Module):
    def __init__(
        self,
        in_channels_all,
        hidden_channels_all,
        conv_order,
        sc_order,
        aggr_norm=False,
        update_func=None,
        n_layers=2,
        ffn_mult=4,
        dropout=0.1,
        expand=2,
        d_state=16,
        max_drop_path=0.1,
        ordering="canonical",
        kernel_dim=None,
        structural_hidden=64,
        residual_scale=0.5,
        aggregate_mode="unnormalized",
        feature_map="elu_plus_one",
        use_layernorm=True,
    ):
        super().__init__()
        self.in_linear_0 = nn.Linear(in_channels_all[0], hidden_channels_all[0])
        self.in_linear_1 = nn.Linear(in_channels_all[1], hidden_channels_all[1])
        self.in_linear_2 = nn.Linear(in_channels_all[2], hidden_channels_all[2])
        d0, d1, d2 = hidden_channels_all

        drop_paths = self._get_drop_path_list(n_layers, max_drop_path)
        self.layers = nn.ModuleList()
        for layer_idx in range(n_layers):
            self.layers.append(
                SCCNNLayerMambaK(
                    in_channels=hidden_channels_all,
                    out_channels=hidden_channels_all,
                    conv_order=conv_order,
                    sc_order=sc_order,
                    aggr_norm=aggr_norm,
                    update_func=update_func,
                    node_block=ResidualMambaUnit(
                        d0,
                        Mamba(d_model=d0, d_state=d_state, d_conv=4, expand=expand),
                        ffn_mult,
                        dropout,
                        drop_paths[layer_idx],
                    ),
                    edge_block=ResidualMambaUnit(
                        d1,
                        Mamba(d_model=d1, d_state=d_state, d_conv=4, expand=expand),
                        ffn_mult,
                        dropout,
                        drop_paths[layer_idx],
                    ),
                    face_block=ResidualMambaUnit(
                        d2,
                        Mamba(d_model=d2, d_state=d_state, d_conv=4, expand=expand),
                        ffn_mult,
                        dropout,
                        drop_paths[layer_idx],
                    ),
                    dropout=dropout,
                    ordering=ordering,
                    kernel_dim=kernel_dim,
                    structural_hidden=structural_hidden,
                    residual_scale=residual_scale,
                    aggregate_mode=aggregate_mode,
                    feature_map=feature_map,
                    use_layernorm=use_layernorm,
                )
            )

    @staticmethod
    def _get_drop_path_list(n_layers, max_drop=0.1):
        if n_layers <= 1 or max_drop <= 0:
            return [0.0] * n_layers
        return [max_drop * i / (n_layers - 1) for i in range(n_layers)]

    def _parse_wrapper_inputs(self, features, incidences, adjacencies):
        if isinstance(features, dict):
            x_0 = features.get("rank_0")
            x_1 = features.get("rank_1")
            x_2 = features.get("rank_2")
        elif isinstance(features, (list, tuple)):
            x_0, x_1, x_2 = features
        else:
            x_0 = getattr(features, "x_0", getattr(features, "rank_0", None))
            x_1 = getattr(features, "x_1", getattr(features, "rank_1", None))
            x_2 = getattr(features, "x_2", getattr(features, "rank_2", None))

        if isinstance(incidences, dict):
            r1 = incidences.get("rank_1")
            r2 = incidences.get("rank_2")
            b1 = r1.get("b1") if isinstance(r1, dict) else r1
            b2 = r2.get("b2") if isinstance(r2, dict) else r2
        else:
            b1, b2 = incidences

        if isinstance(adjacencies, dict):
            L0 = adjacencies.get("rank_0")
            r1 = adjacencies.get("rank_1")
            L1d = r1.get("down", r1.get("lower")) if isinstance(r1, dict) else r1
            L1u = r1.get("up", r1.get("upper")) if isinstance(r1, dict) else r1
            L2 = adjacencies.get("rank_2")
        else:
            L0, L1d, L1u, L2 = adjacencies
        return (x_0, x_1, x_2), (L0, L1d, L1u, L2), (b1, b2)

    def forward(self, features, incidences=None, adjacencies=None):
        x_all, laplacian_all, incidence_all = self._parse_wrapper_inputs(
            features, incidences, adjacencies
        )
        device = x_all[0].device
        laplacian_all = tuple(
            x.to(device) if isinstance(x, torch.Tensor) else x for x in laplacian_all
        )
        incidence_all = tuple(
            x.to(device) if isinstance(x, torch.Tensor) else x for x in incidence_all
        )
        x_all = (
            self.in_linear_0(x_all[0]),
            self.in_linear_1(x_all[1]),
            self.in_linear_2(x_all[2]),
        )
        for layer in self.layers:
            x_all = layer(x_all, laplacian_all, incidence_all)
        return {"rank_0": x_all[0], "rank_1": x_all[1], "rank_2": x_all[2]}
