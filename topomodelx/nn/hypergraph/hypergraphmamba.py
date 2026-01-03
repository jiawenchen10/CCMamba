
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Union, List, Optional
from torch_scatter import scatter_mean
from mamba_ssm import Mamba



class FeedForward(nn.Module):
    def __init__(self, dim: int, mult: int = 4, dropout: float = 0.1):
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

class BiMambaUnit(nn.Module):

    def __init__(
        self,
        d_model: int,
        d_state: int = 16,
        expand: int = 2,
        dropout: float = 0.1,
        ffn_mult: int = 4,
        bidirectional: bool = True,
    ):
        super().__init__()
        self.d_model = d_model
        self.bidirectional = bidirectional


        self.mamba_fwd = Mamba(d_model=d_model, d_state=d_state, expand=expand)
        self.mamba_bwd = Mamba(d_model=d_model, d_state=d_state, expand=expand) if bidirectional else None


        assert d_model % expand == 0, f"d_model={d_model} must be divisible by expand={expand}"

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn   = FeedForward(d_model, mult=ffn_mult, dropout=dropout)


        self._alpha = nn.Parameter(torch.tensor(0.5))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: [B, L, D]
        """
        B, L, D = x.shape
        if L == 0:
            return x 

        h = self.norm1(x)


        y_fwd = self.mamba_fwd(h)  # [B, L, D]

        if self.bidirectional:

            h_rev = torch.flip(h, dims=[1])
            y_bwd = self.mamba_bwd(h_rev)
            y_bwd = torch.flip(y_bwd, dims=[1])
            alpha = torch.sigmoid(self._alpha)  # ∈(0,1)
            y = alpha * y_fwd + (1.0 - alpha) * y_bwd
        else:
            y = y_fwd

        y = self.dropout(y) + x  
        y2 = self.ffn(self.norm2(y))
        y2 = self.dropout(y2) + y  
        return y2



class HypergraphMambaLayer(nn.Module):

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        heads: int = 4,                 
        d_state: int = 16,
        expand: int = 2,
        dropout: float = 0.1,
        ffn_mult: int = 4,
        bidirectional: bool = True,
        residual: bool = True,
    ):
        super().__init__()
        self.heads = heads
        self.out_channels = out_channels
        self.residual = residual


        self.linear_in  = nn.Linear(in_channels, out_channels)
        self.core       = BiMambaUnit(d_model=out_channels, d_state=d_state, expand=expand,
                                      dropout=dropout, ffn_mult=ffn_mult, bidirectional=bidirectional)
        self.linear_out = nn.Linear(out_channels, out_channels)


        self.node_norm = nn.LayerNorm(out_channels)
        self.dropout   = nn.Dropout(dropout)

    @staticmethod
    def _to_edge_index(edge_index: torch.Tensor) -> torch.Tensor:

        if not isinstance(edge_index, torch.Tensor):
            edge_index = edge_index.coalesce().indices()
        elif edge_index.is_sparse:
            edge_index = edge_index.to_dense()
        return edge_index.long()

    def forward(
        self,
        x: torch.Tensor,                # [N, Fin]
        edge_index: torch.Tensor,       # [2, E]  (node_idx, hyper_idx)
        edge_attr: Optional[torch.Tensor] = None,
        edge_weight: Optional[torch.Tensor] = None,
        num_nodes: Optional[int] = None,
        num_edges: Optional[int] = None,
    ) -> torch.Tensor:
        device = x.device
        edge_index = self._to_edge_index(edge_index)
        node_idx  = edge_index[0]
        hyper_idx = edge_index[1]

        N = num_nodes if num_nodes is not None else (int(node_idx.max()) + 1 if node_idx.numel() > 0 else x.size(0))
        E = num_edges if num_edges is not None else (int(hyper_idx.max()) + 1 if hyper_idx.numel() > 0 else 0)


        x_in = self.linear_in(x)                     # [N, D]
        if E == 0:

            x_out = self.node_norm(x_in)
            return self.dropout(x_out) if not self.residual else self.dropout(x_out + x_in)

        hyper_emb = scatter_mean(
            x_in[node_idx], hyper_idx, dim=0, dim_size=E
        )                                            # [E, D]


        seq = hyper_emb.unsqueeze(0)                 # [1, E, D]
        seq = self.core(seq)                         # [1, E, D]
        h = seq.squeeze(0)                           # [E, D]


        h = self.linear_out(h)                       # [E, D]


        node_emb = scatter_mean(
            h[hyper_idx], node_idx, dim=0, dim_size=N
        )                                            # [N, D]




        node_emb = self.node_norm(node_emb)
        if self.residual and node_emb.shape == x_in.shape:
            node_emb = node_emb + x_in


        return self.dropout(node_emb)








class HypergraphMamba(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        hidden_dim: int = 128,
        num_heads: Union[int, List[int]] = 1,
        n_layers: int = 1,
        d_state: int = 16,
        expand: int = 2,
        dropout: float = 0.1,
        norm: str = "layer",            # "layer" | "batch" | "none"
        residual: bool = True,
        ffn_mult: int = 4,
        bidirectional: bool = True,
    ):
        super().__init__()
        self.n_layers  = n_layers
        self.residual  = residual
        self.hidden_dim = hidden_dim


        if isinstance(num_heads, int):
            self.heads = [num_heads] * n_layers
        elif isinstance(num_heads, (list, tuple)) and len(num_heads) == n_layers:
            self.heads = list(num_heads)
        else:
            raise ValueError(f"num_heads must be int or list of length {n_layers}, got {num_heads}")


        self.layers = nn.ModuleList()
        self.norms  = nn.ModuleList()

        for l in range(n_layers):
            in_c = in_channels if l == 0 else hidden_dim
            self.layers.append(
                HypergraphMambaLayer(
                    in_channels=in_c,
                    out_channels=hidden_dim,   # d_model = hidden_dim
                    heads=self.heads[l],
                    d_state=d_state,
                    expand=expand,
                    dropout=dropout,
                    ffn_mult=ffn_mult,
                    bidirectional=bidirectional,
                    residual=True,           
                )
            )
            if norm == "layer":
                self.norms.append(nn.LayerNorm(hidden_dim))
            elif norm == "batch":
                self.norms.append(nn.BatchNorm1d(hidden_dim))
            else:
                self.norms.append(nn.Identity())

        self.out_proj = nn.Linear(hidden_dim, out_channels)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: Optional[torch.Tensor] = None,
        edge_weight: Optional[torch.Tensor] = None,
        num_nodes: Optional[int] = None,
        num_edges: Optional[int] = None,
    ) -> torch.Tensor:
        out = x
        for i, layer in enumerate(self.layers):
            prev = out
            out = layer(out, edge_index, edge_attr=edge_attr, edge_weight=edge_weight,
                        num_nodes=num_nodes, num_edges=num_edges)
            
            if self.residual and out.shape == prev.shape:
                out = out + prev
            out = self.norms[i](out)

        return self.out_proj(out)

































# # -------------------------
# # 多层 Hypergraph Mamba（堆叠 + 残差 + 归一化）
# # -------------------------



# # # -------------------------
# # # Smoke Test
# # # -------------------------
# # if __name__ == "__main__":
# #     x = torch.randn(5, 8).cuda()  # [num_nodes, in_channels]
# #     edge_index = torch.tensor([
# #         [0, 1, 2, 3, 4, 0, 2],  # node_idx
# #         [0, 0, 1, 1, 2, 2, 2]   # hyper_idx
# #     ]).cuda()
# #     edge_weight = torch.tensor([1.0, 0.5, 1.0, 0.8, 1.2, 0.7, 1.0]).cuda()

# #     model = Hypergraphmamba(
# #         in_channels=8,
# #         out_channels=128,
# #         hidden_dim=64,
# #         num_heads=4,
# #         n_layers=2,
# #         dropout=0.1,
# #         use_edge_norm=False
# #     ).cuda()

# #     out = model(x, edge_index, edge_weight=edge_weight)
# #     print('out', out.shape)  # [num_nodes, 128]