import torch
from torch import nn
from mamba_ssm import Mamba



class FeedForward(nn.Module):


    def __init__(self, dim, mult=4, dropout=0.1):
        super().__init__()
        hidden = int(mult * dim)
        self.net = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


class DropPath(nn.Module):


    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        self.drop_prob = float(drop_prob)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep_prob = 1.0 - self.drop_prob


        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = keep_prob + torch.rand(
            shape, dtype=x.dtype, device=x.device
        )
        random_tensor.floor_()
        return x / keep_prob * random_tensor


class ResidualMambaUnit(nn.Module):


    def __init__(self, d_model, mamba_block, ffn_mult=4, dropout=0.1, drop_path=0.0):
        super().__init__()
        self.d_model = d_model
        self.mamba = mamba_block

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

        self.ffn = FeedForward(d_model, mult=ffn_mult, dropout=dropout)
        self.dropout = nn.Dropout(dropout)

        self.drop_path1 = DropPath(drop_path) if drop_path > 0 else nn.Identity()
        self.drop_path2 = DropPath(drop_path) if drop_path > 0 else nn.Identity()

    def forward(self, x):  # x: [B, L, D]
        
        h = self.mamba(self.norm1(x))
        h = self.dropout(h)
        x = x + self.drop_path1(h)

        h = self.ffn(self.norm2(x))
        h = self.dropout(h)
        x = x + self.drop_path2(h)

        return x





class SCCNNLayerMamba(nn.Module):
    

    def __init__(
        self,
        in_channels, out_channels,
        conv_order, sc_order,
        aggr_norm=False, update_func=None,
        node_block: ResidualMambaUnit = None,
        edge_block: ResidualMambaUnit = None,
        face_block: ResidualMambaUnit = None,
        dropout=0.1,
    ):
        super().__init__()
        self.in_channels_0, self.in_channels_1, self.in_channels_2 = in_channels
        self.out_channels_0, self.out_channels_1, self.out_channels_2 = out_channels

        self.conv_order = conv_order
        self.sc_order = sc_order
        self.max_rank = sc_order
        self.aggr_norm = aggr_norm
        self.update_func = update_func
        self.dropout = nn.Dropout(dropout)

        assert node_block and edge_block and face_block
        self.node_block = node_block
        self.edge_block = edge_block
        self.face_block = face_block


        self.ln_0 = nn.LayerNorm(self.in_channels_0)
        self.ln_1 = nn.LayerNorm(self.in_channels_1)
        self.ln_2 = nn.LayerNorm(self.in_channels_2)


        self.pre_0 = nn.Linear(
            self.in_channels_0 + self.in_channels_1, self.node_block.d_model
        )
        self.pre_1 = nn.Linear(
            self.in_channels_1 + self.in_channels_0 + self.in_channels_2,
            self.edge_block.d_model,
        )
        self.pre_2 = nn.Linear(
            self.in_channels_2 + self.in_channels_1, self.face_block.d_model
        )


        self.proj_0 = (
            nn.Linear(self.node_block.d_model, self.out_channels_0)
            if self.node_block.d_model != self.out_channels_0
            else nn.Identity()
        )
        self.proj_1 = (
            nn.Linear(self.edge_block.d_model, self.out_channels_1)
            if self.edge_block.d_model != self.out_channels_1
            else nn.Identity()
        )
        self.proj_2 = (
            nn.Linear(self.face_block.d_model, self.out_channels_2)
            if self.face_block.d_model != self.out_channels_2
            else nn.Identity()
        )

    @staticmethod
    def _safe_mm(A, X, out_rows=None, out_feats=None):
        
        

        if isinstance(A, dict):
            if "matrix" in A:
                A = A["matrix"]
            elif "data" in A:
                A = A["data"]
            elif "b1" in A or "b2" in A:
                A = next(iter(A.values()))
            else:
                A = None

        if not isinstance(A, torch.Tensor):
            rows = out_rows if out_rows is not None else X.shape[0]
            feats = X.shape[1] if X.ndim == 2 else (out_feats or 1)
            return X.new_zeros((rows, feats))


        if A.is_sparse or A.is_sparse_csr:
            return torch.sparse.mm(A, X)


        return A @ X

    def forward(self, x_all, laplacian_all, incidence_all):
        x_0, x_1, x_2 = x_all
        N0, N1, N2 = x_0.shape[0], x_1.shape[0], x_2.shape[0]

        if isinstance(incidence_all, dict):
            b1 = incidence_all.get("b1", None)
            b2 = incidence_all.get("b2", None)
        else:
            assert isinstance(incidence_all, (list, tuple)) and len(incidence_all) == 2
            b1, b2 = incidence_all
            

        x0_ln = self.ln_0(x_0)
        x1_ln = self.ln_1(x_1)
        x2_ln = self.ln_2(x_2)

        # ----- Node -----
        x1_to_0 = self._safe_mm(
            b1, x1_ln, out_rows=N0, out_feats=x_1.shape[1]
        )
        node_in = torch.cat([x0_ln, x1_to_0], dim=-1)
        node_seq = self.pre_0(node_in).unsqueeze(0)      # [1, N0, d0]
        node_seq = self.dropout(node_seq)
        node_out = self.node_block(node_seq).squeeze(0)  # [N0, d0]
        node_out = self.proj_0(node_out)

        # ----- Edge -----
        # b1^T @ x0_ln
        x0_to_1 = self._safe_mm(
            b1.transpose(0, 1) if isinstance(b1, torch.Tensor) else b1,
            x0_ln,
            out_rows=N1,
            out_feats=x_0.shape[1],
        )
        # b2 @ x2_ln
        x2_to_1 = self._safe_mm(
            b2, x2_ln, out_rows=N1, out_feats=x_2.shape[1]
        )
        edge_in = torch.cat([x1_ln, x0_to_1, x2_to_1], dim=-1)
        edge_seq = self.pre_1(edge_in).unsqueeze(0)      # [1, N1, d1]
        edge_seq = self.dropout(edge_seq)
        edge_out = self.edge_block(edge_seq).squeeze(0)  # [N1, d1]
        edge_out = self.proj_1(edge_out)

        # ----- Face -----
        if N2 == 0 or x_2.numel() == 0:
            face_out = x_2.new_zeros((0, self.out_channels_2))
        else:
            # b2^T @ x1_ln
            x1_to_2 = self._safe_mm(
                b2.transpose(0, 1) if isinstance(b2, torch.Tensor) else b2,
                x1_ln,
                out_rows=N2,
                out_feats=x_1.shape[1],
            )
            face_in = torch.cat([x2_ln, x1_to_2], dim=-1)
            face_seq = self.pre_2(face_in).unsqueeze(0)      # [1, N2, d2]
            face_seq = self.dropout(face_seq)
            face_out = self.face_block(face_seq).squeeze(0)  # [N2, d2]
            face_out = self.proj_2(face_out)

        return node_out, edge_out, face_out




class SMamba(nn.Module):
    

    def __init__(
        self,
        in_channels_all,       # (c0, c1, c2)
        hidden_channels_all,   # (h0, h1, h2) = d_model for 
        
        conv_order, sc_order,
        aggr_norm=False, update_func=None,
        n_layers=2,
        ffn_mult=4,
        dropout=0.1,
        expand=2,             
        max_drop_path=0.1,     
        
    ):
        super().__init__()
        self.dropout = dropout
        self.conv_order = conv_order
        self.sc_order = sc_order
        self.aggr_norm = aggr_norm
        self.update_func = update_func


        self.in_linear_0 = nn.Linear(in_channels_all[0], hidden_channels_all[0])
        self.in_linear_1 = nn.Linear(in_channels_all[1], hidden_channels_all[1])
        self.in_linear_2 = nn.Linear(in_channels_all[2], hidden_channels_all[2])

        d0, d1, d2 = hidden_channels_all
        self.hidden_channels_all = hidden_channels_all
        self.expand = expand
        self.n_layers = n_layers
        self.max_drop_path = max_drop_path

        drop_paths = self._get_drop_path_list(n_layers, max_drop_path)
        
        self.layers = nn.ModuleList()
        for layer_idx in range(n_layers):
            mamba_0 = Mamba(d_model=d0, d_state=16, d_conv=4, expand=expand)
            mamba_1 = Mamba(d_model=d1, d_state=16, d_conv=4, expand=expand)
            mamba_2 = Mamba(d_model=d2, d_state=16, d_conv=4, expand=expand)
            
            for m in (mamba_0, mamba_1, mamba_2):
                assert m.d_model % getattr(m, "expand", expand) == 0, \
                    f"d_model {m.d_model} not divisible by expand={getattr(m, 'expand', expand)}"

            dp = drop_paths[layer_idx]

            layer = SCCNNLayerMamba(
                in_channels=hidden_channels_all,
                out_channels=hidden_channels_all,
                conv_order=conv_order,
                sc_order=sc_order,
                aggr_norm=aggr_norm,
                update_func=update_func,
                node_block=ResidualMambaUnit(d0, mamba_0, ffn_mult, dropout, drop_path=dp),
                edge_block=ResidualMambaUnit(d1, mamba_1, ffn_mult, dropout, drop_path=dp),
                face_block=ResidualMambaUnit(d2, mamba_2, ffn_mult, dropout, drop_path=dp),
                dropout=dropout,
            )
            self.layers.append(layer)

    @staticmethod
    def _get_drop_path_list(n_layers, max_drop=0.1):
        

        if n_layers <= 1 or max_drop <= 0:
            return [0.0 for _ in range(n_layers)]
        return [max_drop * i / (n_layers - 1) for i in range(n_layers)]
    

    def _parse_wrapper_inputs(self, features, incidences, adjacencies):
        
        if isinstance(features, dict):
            x_0 = features.get("rank_0", None)
            x_1 = features.get("rank_1", None)
            x_2 = features.get("rank_2", None)
        elif isinstance(features, (list, tuple)):
            x_0, x_1, x_2 = features
        else:
            raise TypeError(f"Unexpected features type: {type(features)}")

        assert all(isinstance(x, torch.Tensor) for x in (x_0, x_1, x_2))

        # incidence
        b1 = b2 = None
        if isinstance(incidences, dict):
            r1 = incidences.get("rank_1", None)
            r2 = incidences.get("rank_2", None)
            b1 = (r1.get("b1") if isinstance(r1, dict) else r1) if r1 is not None else None
            b2 = (r2.get("b2") if isinstance(r2, dict) else r2) if r2 is not None else None
        elif isinstance(incidences, (list, tuple)):
            b1, b2 = incidences
        incidence_all = (b1, b2)


        L0 = L1d = L1u = L2 = None
        if isinstance(adjacencies, dict):
            L0 = adjacencies.get("rank_0", None)
            r1 = adjacencies.get("rank_1", None)
            if isinstance(r1, dict):
                L1d = r1.get("down", r1.get("lower", None))
                L1u = r1.get("up",   r1.get("upper", None))
            else:
                L1d = L1u = r1
            L2 = adjacencies.get("rank_2", None)
        elif isinstance(adjacencies, (list, tuple)) and len(adjacencies) == 4:
            L0, L1d, L1u, L2 = adjacencies
        laplacian_all = (L0, L1d, L1u, L2)

        return (x_0, x_1, x_2), laplacian_all, incidence_all

    def forward(self, features, incidences=None, adjacencies=None):
        x_all, laplacian_all, incidence_all = self._parse_wrapper_inputs(
            features, incidences, adjacencies
        )
        x_0, x_1, x_2 = x_all
        device = x_0.device
        

        def to_dev(t):
            return t.to(device) if isinstance(t, torch.Tensor) else t

        laplacian_all = tuple(to_dev(l) if l is not None else None for l in laplacian_all)
        incidence_all = tuple(to_dev(b) if b is not None else None for b in incidence_all)
        
        x_all = (
            self.in_linear_0(x_0),
            self.in_linear_1(x_1),
            self.in_linear_2(x_2),
        )


        for layer in self.layers:
            x_all = layer(x_all, laplacian_all, incidence_all)

        return {"rank_0": x_all[0], "rank_1": x_all[1], "rank_2": x_all[2]}




class MultiHeadSCCNNLayerMamba(nn.Module):
    

    def __init__(self, heads: list, out_channels, dropout=0.1):
        
        super().__init__()
        assert len(heads) > 0

        self.heads = nn.ModuleList(heads)
        self.num_heads = len(heads)

        self.out_channels_0, self.out_channels_1, self.out_channels_2 = out_channels


        self.max_rank = heads[0].max_rank 
        
        self.proj_0 = nn.Linear(self.num_heads * self.out_channels_0,
                                self.out_channels_0)
        self.proj_1 = nn.Linear(self.num_heads * self.out_channels_1,
                                self.out_channels_1)
        self.proj_2 = nn.Linear(self.num_heads * self.out_channels_2,
                                self.out_channels_2)

        self.dropout = nn.Dropout(dropout)

    def forward(self, x_all, laplacian_all, incidence_all):
        """
        x_all: (x_0, x_1, x_2)
        laplacian_all: (L0, L1d, L1u, L2)
        incidence_all: (b1, b2)

        return：
            (x_0_out, x_1_out, x_2_out)
        """
        x0_list, x1_list, x2_list = [], [], []

        for head in self.heads:
            x0_h, x1_h, x2_h = head(x_all, laplacian_all, incidence_all)
            x0_list.append(x0_h)
            x1_list.append(x1_h)
            x2_list.append(x2_h)

        # [N0, H*C0] / [N1, H*C1] / [N2, H*C2]
        x0_cat = torch.cat(x0_list, dim=-1)
        x1_cat = torch.cat(x1_list, dim=-1)
        x2_cat = torch.cat(x2_list, dim=-1)

        # 投影回原 out_channels_*
        x0_out = self.proj_0(self.dropout(x0_cat))
        x1_out = self.proj_1(self.dropout(x1_cat))
        x2_out = self.proj_2(self.dropout(x2_cat))

        return x0_out, x1_out, x2_out



class SMambaMultiHead(nn.Module):

    def __init__(
        self,
        in_channels_all,       # (c0, c1, c2)
        hidden_channels_all,   # (h0, h1, h2)
        conv_order, sc_order,
        aggr_norm=False, update_func=None,
        n_layers=2,
        ffn_mult=4,
        dropout=0.1,
        expand=2,
        max_drop_path=0.1,
        num_heads=4,            
    ):
        super().__init__()
        self.dropout = dropout
        self.conv_order = conv_order
        self.sc_order = sc_order
        self.aggr_norm = aggr_norm
        self.update_func = update_func
        self.num_heads = num_heads

        
        self.in_linear_0 = nn.Linear(in_channels_all[0], hidden_channels_all[0])
        self.in_linear_1 = nn.Linear(in_channels_all[1], hidden_channels_all[1])
        self.in_linear_2 = nn.Linear(in_channels_all[2], hidden_channels_all[2])

        d0, d1, d2 = hidden_channels_all
        self.hidden_channels_all = hidden_channels_all
        self.expand = expand
        self.n_layers = n_layers
        self.max_drop_path = max_drop_path

        drop_paths = self._get_drop_path_list(n_layers, max_drop_path)

        self.layers = nn.ModuleList()
        for layer_idx in range(n_layers):
            dp = drop_paths[layer_idx]
            
            heads = []
            for _ in range(num_heads):
                mamba_0 = Mamba(d_model=d0, d_state=16, d_conv=4, expand=expand)
                mamba_1 = Mamba(d_model=d1, d_state=16, d_conv=4, expand=expand)
                mamba_2 = Mamba(d_model=d2, d_state=16, d_conv=4, expand=expand)
                

                for m in (mamba_0, mamba_1, mamba_2):
                    assert m.d_model % getattr(m, "expand", expand) == 0, \
                        f"d_model {m.d_model} not divisible by expand={getattr(m, 'expand', expand)}"

                node_block = ResidualMambaUnit(d0, mamba_0, ffn_mult, dropout, drop_path=dp)
                edge_block = ResidualMambaUnit(d1, mamba_1, ffn_mult, dropout, drop_path=dp)
                face_block = ResidualMambaUnit(d2, mamba_2, ffn_mult, dropout, drop_path=dp)

                head_layer = SCCNNLayerMamba(
                    in_channels=hidden_channels_all,
                    out_channels=hidden_channels_all,
                    conv_order=conv_order,
                    sc_order=sc_order,
                    aggr_norm=aggr_norm,
                    update_func=update_func,
                    node_block=node_block,
                    edge_block=edge_block,
                    face_block=face_block,
                    dropout=dropout,
                )
                heads.append(head_layer)
                
            layer = MultiHeadSCCNNLayerMamba(
                heads=heads,
                out_channels=hidden_channels_all,
                dropout=dropout,
            )
            self.layers.append(layer)

    @staticmethod
    def _get_drop_path_list(n_layers, max_drop=0.1):
        if n_layers <= 1 or max_drop <= 0:
            return [0.0 for _ in range(n_layers)]
        return [max_drop * i / (n_layers - 1) for i in range(n_layers)]

    def _parse_wrapper_inputs(self, features, incidences, adjacencies):
        
        if isinstance(features, dict):
            x_0 = features.get("rank_0", None)
            x_1 = features.get("rank_1", None)
            x_2 = features.get("rank_2", None)
        elif isinstance(features, (list, tuple)):
            x_0, x_1, x_2 = features
        else:
            raise TypeError(f"Unexpected features type: {type(features)}")

        assert all(isinstance(x, torch.Tensor) for x in (x_0, x_1, x_2))

        b1 = b2 = None
        if isinstance(incidences, dict):
            r1 = incidences.get("rank_1", None)
            r2 = incidences.get("rank_2", None)
            b1 = (r1.get("b1") if isinstance(r1, dict) else r1) if r1 is not None else None
            b2 = (r2.get("b2") if isinstance(r2, dict) else r2) if r2 is not None else None
        elif isinstance(incidences, (list, tuple)):
            b1, b2 = incidences
        incidence_all = (b1, b2)

        L0 = L1d = L1u = L2 = None
        if isinstance(adjacencies, dict):
            L0 = adjacencies.get("rank_0", None)
            r1 = adjacencies.get("rank_1", None)
            if isinstance(r1, dict):
                L1d = r1.get("down", r1.get("lower", None))
                L1u = r1.get("up",   r1.get("upper", None))
            else:
                L1d = L1u = r1
            L2 = adjacencies.get("rank_2", None)
        elif isinstance(adjacencies, (list, tuple)) and len(adjacencies) == 4:
            L0, L1d, L1u, L2 = adjacencies
        laplacian_all = (L0, L1d, L1u, L2)

        return (x_0, x_1, x_2), laplacian_all, incidence_all

    def forward(self, features, incidences=None, adjacencies=None):
        x_all, laplacian_all, incidence_all = self._parse_wrapper_inputs(
            features, incidences, adjacencies
        )
        x_0, x_1, x_2 = x_all
        device = x_0.device

        def to_dev(t):
            return t.to(device) if isinstance(t, torch.Tensor) else t

        laplacian_all = tuple(to_dev(l) if l is not None else None for l in laplacian_all)
        incidence_all = tuple(to_dev(b) if b is not None else None for b in incidence_all)
        
        x_all = (
            self.in_linear_0(x_0),
            self.in_linear_1(x_1),
            self.in_linear_2(x_2),
        )
        

        for layer in self.layers:
            x_all = layer(x_all, laplacian_all, incidence_all)

        return {"rank_0": x_all[0], "rank_1": x_all[1], "rank_2": x_all[2]}









































# # # import torch

# import torch

# # 假设 5 个节点，6 条边，3 个面
# N0, Ne, N2 = 5, 6, 3
# x0 = torch.randn(N0, 16).cuda()
# x1 = torch.randn(Ne, 16).cuda()
# x2 = torch.randn(N2, 16).cuda()

# # Laplacian 占位
# lap0 = torch.eye(N0).cuda()
# lap0 = torch.eye(N0).cuda()
# lap_down1 = torch.eye(Ne).cuda()
# lap_up1 = torch.eye(Ne).cuda()
# lap2 = torch.eye(N2).cuda()

# laplacian_all = (lap0, lap_down1, lap_up1, lap2) 

# # incidence 占位
# b1 = torch.zeros((N0, Ne)).cuda()
# b2 = torch.zeros((Ne, N2)).cuda()
# incidence_all = (b1, b2)

# # forward
# model = SMamba(
#     in_channels_all=16,
#     hidden_channels_all =16,
#     n_layers=1,
#     aggr_norm=False,
# ).cuda()
# y0, y1, y2 = model((x0, x1, x2), laplacian_all, incidence_all)
# print(y0.shape, y1.shape, y2.shape)
