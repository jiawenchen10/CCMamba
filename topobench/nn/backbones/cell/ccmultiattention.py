import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
# 1. 多头 Attention Block（替换原 MultiHeadAttentionBlock）
# ============================================================

class MultiHeadAttentionBlock(nn.Module):
    """
    多头注意力块 (用于替换 Attention)
    输入:  x (B, N, d_model)
    输出:  out (B, N, d_model)
    """

    def __init__(self, d_model, num_heads, dropout=0.0):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads

        # 统一 QKV 投影
        self.qkv_proj = nn.Linear(d_model, d_model * 3)

        # PyTorch 自带多头注意力
        self.attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )

        # FFN 替代 Attention 的三个分支（har/sol/irr）
        self.ffn = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Linear(4 * d_model, d_model)
        )

    def forward(self, x):
        # x: (B, N, C)
        B, N, C = x.shape

        # 得到 Q/K/V
        qkv = self.qkv_proj(x)
        q, k, v = qkv.chunk(3, dim=-1)

        # 多头注意力
        attn_out, _ = self.attn(q, k, v)  # (B, N, C)

        # 残差 + FFN
        out = attn_out + self.ffn(attn_out)
        return out



# ============================================================
# 2. Attention 版本的 CC Layer（替换 CCAttentionLayer）
# ============================================================

class CCAttentionLayer(nn.Module):
    """
    Attention 版本的 CC Layer
    完全替换原来的 CCAttentionLayer（保持接口不变）
    """

    def __init__(
        self,
        F_in: int,
        F_out: int,
        num_heads: int = 1,
        dropout: float = 0.0,
        use_layernorm: bool = True,
        use_residual: bool = True,
        use_graph_mix: bool = False,
    ):
        super().__init__()

        self.use_residual = use_residual
        self.use_graph_mix = use_graph_mix

        # 输入通道映射
        self.in_proj = nn.Linear(F_in, F_out) if F_in != F_out else nn.Identity()

        # 两个 LayerNorm
        self.norm1 = nn.LayerNorm(F_out) if use_layernorm else nn.Identity()
        self.norm2 = nn.LayerNorm(F_out) if use_layernorm else nn.Identity()

        # 多头 Attention（替换 Attention）
        self.mh_attn = MultiHeadAttentionBlock(
            d_model=F_out,
            num_heads=num_heads,
            dropout=dropout
        )

        # 可选 Graph-Mix
        if self.use_graph_mix:
            self.graph_gate = nn.Parameter(torch.zeros(1))

        self.dropout = nn.Dropout(dropout)

    def forward(self, xe, Lu=None, Ld=None):
        # xe: (B, N, F)
        if xe.dim() == 2:
            xe = xe.unsqueeze(0)
            squeezed = True
        else:
            squeezed = False

        # 输入映射
        h = self.in_proj(xe)
        residual = h

        # LN + Attention
        h_norm = self.norm1(h)
        out = self.mh_attn(h_norm)

        # 图结构混合
        if self.use_graph_mix and (Lu is not None or Ld is not None):
            graph_out = 0.0
            if Lu is not None:
                graph_out += torch.matmul(Lu, out)
            if Ld is not None:
                graph_out += torch.matmul(Ld, out)
            out += torch.tanh(self.graph_gate) * graph_out

        # dropout
        out = self.dropout(out)

        # 残差
        if self.use_residual:
            out = out + residual

        # 第二个 LayerNorm
        out = self.norm2(out)

        if squeezed:
            out = out.squeeze(0)

        return out



# ============================================================
# 3. 多层 Attention 模型（替换原 CCMultiAttention）
# ============================================================

class CCMultiAttention(nn.Module):
    """
    多层 Attention 模型，用于与 CCMultiAttention 做公平对比。
    """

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

            # 最后一层是否激活
            if i < len(self.layers) - 1 or self.last_act:
                x = x.relu()

        return x



# # ============================================================
# # 4. 简单测试
# # ============================================================

# if __name__ == "__main__":
#     B, N, C = 2, 10, 32
#     x = torch.randn(B, N, C)

#     model = CCMultiAttention(in_channels=C, n_layers=3, dropout=0.1)
#     out = model(x)

#     print("input :", x.shape)
#     print("output:", out.shape)
