import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiHeadAttentionBlock(nn.Module):
    """
    Multi-head attention block (used to replace Attention)

    Input: x (B, N, d_model)

    Output: out (B, N, d_model)
    """

    def __init__(self, d_model, num_heads, dropout=0.0):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads

 
        self.qkv_proj = nn.Linear(d_model, d_model * 3)

 
        self.attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )

 
        self.ffn = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Linear(4 * d_model, d_model)
        )

    def forward(self, x):
        # x: (B, N, C)
        B, N, C = x.shape

        qkv = self.qkv_proj(x)
        q, k, v = qkv.chunk(3, dim=-1)

        attn_out, _ = self.attn(q, k, v)  # (B, N, C)

        out = attn_out + self.ffn(attn_out)
        return out



 

class CCAttentionLayer(nn.Module):


    def __init__(
        self,
        F_in: int,
        F_out: int,
        num_heads: int = 4,
        dropout: float = 0.0,
        use_layernorm: bool = True,
        use_residual: bool = True,
        use_graph_mix: bool = False,
    ):
        super().__init__()

        self.use_residual = use_residual
        self.use_graph_mix = use_graph_mix


        self.in_proj = nn.Linear(F_in, F_out) if F_in != F_out else nn.Identity()


        self.norm1 = nn.LayerNorm(F_out) if use_layernorm else nn.Identity()
        self.norm2 = nn.LayerNorm(F_out) if use_layernorm else nn.Identity()

        self.mh_attn = MultiHeadAttentionBlock(
            d_model=F_out,
            num_heads=num_heads,
            dropout=dropout
        )


        if self.use_graph_mix:
            self.graph_gate = nn.Parameter(torch.zeros(1))

        self.dropout = nn.Dropout(dropout)

    def forward(self, xe, Lu=None, Ld=None):

        if xe.dim() == 2:
            xe = xe.unsqueeze(0)
            squeezed = True
        else:
            squeezed = False


        h = self.in_proj(xe)
        residual = h

        # LN + Attention
        h_norm = self.norm1(h)
        out = self.mh_attn(h_norm)


        if self.use_graph_mix and (Lu is not None or Ld is not None):
            graph_out = 0.0
            if Lu is not None:
                graph_out += torch.matmul(Lu, out)
            if Ld is not None:
                graph_out += torch.matmul(Ld, out)
            out += torch.tanh(self.graph_gate) * graph_out

        # dropout
        out = self.dropout(out)


        if self.use_residual:
            out = out + residual


        out = self.norm2(out)

        if squeezed:
            out = out.squeeze(0)

        return out


class CCMultiAttention(nn.Module):


    def __init__(self, in_channels, n_layers=2, dropout=0.0, last_act=False):
        super().__init__()
        self.d = dropout
        self.last_act = last_act

        self.layers = nn.ModuleList([
            CCAttentionLayer(
                F_in=in_channels,
                F_out=in_channels,
                num_heads=4,
                dropout=dropout,
            )
            for _ in range(n_layers)
        ])

    def forward(self, x, Ld=None, Lu=None):
        for i, layer in enumerate(self.layers):
            x = layer(F.dropout(x, p=self.d, training=self.training), Lu, Ld)

 
            if i < len(self.layers) - 1 or self.last_act:
                x = x.relu()

        return x


