import torch
import torch.nn as nn
import torch.nn.functional as F
from mamba_ssm import Mamba




class MultiHeadMambaBlock(nn.Module):
    r"""
    多头 Mamba / 通道分组块：
    把 d_model 按 num_heads 分成 num_heads 个 head，每个 head 各自过：
        Linear(har) + Mamba(sol) + Mamba(irr)

    输入:  x 形状 (B, N, d_model)
    输出:  out 形状 (B, N, d_model)
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int = 4,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
    ):
        super().__init__()
        assert d_model % num_heads == 0, "d_model 必须能被 num_heads 整除"
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads

        # 每个 head 自己的一套 harmonic + sol_mamba + irr_mamba
        self.har_heads = nn.ModuleList([
            nn.Linear(self.head_dim, self.head_dim)
            for _ in range(num_heads)
        ])

        self.sol_heads = nn.ModuleList([
            Mamba(
                d_model=self.head_dim,
                d_state=d_state,
                d_conv=d_conv,
                expand=expand,
            )
            for _ in range(num_heads)
        ])

        self.irr_heads = nn.ModuleList([
            Mamba(
                d_model=self.head_dim,
                d_state=d_state,
                d_conv=d_conv,
                expand=expand,
            )
            for _ in range(num_heads)
        ])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, N, d_model)
        B, N, C = x.shape
        assert C == self.d_model

        # 在最后一维切成 num_heads 段，每段 (B, N, head_dim)
        head_inputs = torch.chunk(x, self.num_heads, dim=-1)

        head_outputs = []
        for i in range(self.num_heads):
            h_i = head_inputs[i]                      # (B, N, head_dim)

            z_h = self.har_heads[i](h_i)             # (B, N, head_dim)
            z_s = self.sol_heads[i](h_i)             # (B, N, head_dim)
            z_i = self.irr_heads[i](h_i)             # (B, N, head_dim)

            out_i = z_h + z_s + z_i                  # (B, N, head_dim)
            head_outputs.append(out_i)

        # 在通道维上拼回去 ⇒ (B, N, d_model)
        out = torch.cat(head_outputs, dim=-1)
        return out





class CCMambaLayer(nn.Module):
    r"""多头 Mamba 版本的 CCMambaLayer。

    Parameters
    ----------
    F_in : int
        输入通道数。
    F_out : int
        输出通道数（内部 d_model）。
    num_heads : int
        多头数（d_model 必须能被 num_heads 整除）。
    d_state, d_conv, expand : int
        Mamba 相关超参数。
    dropout : float
        dropout 比例。
    use_layernorm : bool
        是否使用 LayerNorm。
    use_residual : bool
        是否使用残差连接。
    use_graph_mix : bool
        是否使用基于 Lu/Ld 的简单图消息混合。
    """

    def __init__(
        self,
        F_in: int,
        F_out: int,
        num_heads: int = 4,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
        dropout: float = 0.0,
        use_layernorm: bool = True,
        use_residual: bool = True,
        use_graph_mix: bool = False,
    ):
        super().__init__()

        self.use_residual = use_residual
        self.use_graph_mix = use_graph_mix

        # 1) 统一映射到 F_out / d_model
        self.in_proj = nn.Linear(F_in, F_out) if F_in != F_out else nn.Identity()

        # 2) LayerNorm
        self.norm1 = nn.LayerNorm(F_out) if use_layernorm else nn.Identity()
        self.norm2 = nn.LayerNorm(F_out) if use_layernorm else nn.Identity()

        # 3) 多头 Mamba Block（内部做：分头 → 每头 (har + 2*Mamba) → concat）
        self.mh_mamba = MultiHeadMambaBlock(
            d_model=F_out,
            num_heads=num_heads,
            d_state=d_state,
            d_conv=d_conv,
            expand=expand,
        )

        # 可选：图结构混合 gate
        if self.use_graph_mix:
            self.graph_gate = nn.Parameter(torch.zeros(1))

        self.dropout = nn.Dropout(dropout)

    def forward(self, xe, Lu=None, Ld=None):
        # xe: (B, N, F_in) or (N, F_in)
        if xe.dim() == 2:
            xe = xe.unsqueeze(0)  # (1, N, F_in)
            squeezed = True
        else:
            squeezed = False

        # 投影到统一通道
        h = self.in_proj(xe)     # (B, N, F_out)
        residual = h

        # 归一化 → 多头 MambaBlock
        h_norm = self.norm1(h)   # (B, N, F_out)
        out = self.mh_mamba(h_norm)  # (B, N, F_out)

        # 可选图混合：对序列维度做 Lu/Ld 的加权
        if self.use_graph_mix and (Lu is not None or Ld is not None):
            B, N, C = out.shape
            graph_out = 0.0
            if Lu is not None:
                # (N,N) @ (B,N,C) -> (B,N,C)
                graph_out = graph_out + torch.matmul(Lu, out)
            if Ld is not None:
                graph_out = graph_out + torch.matmul(Ld, out)
            out = out + torch.tanh(self.graph_gate) * graph_out

        out = self.dropout(out)

        # 残差 + 第二次归一化
        if self.use_residual:
            out = out + residual
        out = self.norm2(out)

        if squeezed and out.shape[0] == 1:
            out = out.squeeze(0)
        return out
    


class CCMultiMamba(nn.Module):
    r"""CCCN-Mamba model.

    Parameters
    ----------
    in_channels : int
        Number of input channels.
    n_layers : int, optional
        Number of layers (default: 2).
    dropout : float, optional
        Dropout rate (default: 0).
    last_act : bool, optional
        If True, applies activation after the last layer (default: False).
    """

    def __init__(self, in_channels, n_layers=2, num_heads=4, dropout=0.0, last_act=False):
        super().__init__()
        self.d = dropout
        self.last_act = last_act

        self.layers = nn.ModuleList([
            CCMambaLayer(in_channels, in_channels, num_heads=num_heads)
            for _ in range(n_layers)
        ])

    def forward(self, x, Ld=None, Lu=None):
        r"""Forward pass.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor, shape (batch, seq_len, in_channels)
        Ld : torch.Tensor, optional
            Domain adjacency matrix (not directly used here, can modulate attention if needed).
        Lu : torch.Tensor, optional
            Label adjacency matrix (not directly used here).

        Returns
        -------
        torch.Tensor
            Output tensor.
        """
        for i, layer in enumerate(self.layers):
            x = layer(F.dropout(x, p=self.d, training=self.training), Lu, Ld)
            if i < len(self.layers) - 1 or self.last_act:
                x = x.relu()
        return x


