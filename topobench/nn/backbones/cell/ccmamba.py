"""
Mamba-based Convolutional Cell Convolutional Network (CCCN-Mamba)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from mamba_ssm import Mamba


class CCMamba(nn.Module):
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

    def __init__(self, in_channels, n_layers=2, dropout=0.0, last_act=False):
        super().__init__()
        self.d = dropout
        self.last_act = last_act

        self.layers = nn.ModuleList([
            CCMambaLayer(in_channels, in_channels)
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





class CCMambaLayer(nn.Module):
    r"""Mamba-based layer of the CCCN-Mamba model.

    Parameters
    ----------
    F_in : int
        Number of input channels.
    F_out : int
        Number of output channels.
    """

    def __init__(self, F_in, F_out):
        super().__init__()

        # harmonic path replaced by simple linear projection
        self.har = nn.Linear(F_in, F_out)

        # Mamba blocks to replace GCNConv (structured message propagation)
        self.sol_mamba = Mamba(
            d_model=F_in,
            d_state=16,     # number of internal states
            d_conv=4,       # convolutional kernel size inside Mamba
            expand=2        # expansion ratio
        )

        self.irr_mamba = Mamba(
            d_model=F_in,
            d_state=16,
            d_conv=4,
            expand=2
        )

        # Output projection (optional)
        self.out_proj = nn.Linear(F_in, F_out)

    def forward(self, xe, Lu=None, Ld=None):
        # 若输入为 (N, F)，则视为单序列
        if xe.dim() == 2:
            xe = xe.unsqueeze(0)  # (1, N, F)

        z_h = self.har(xe)
        z_s = self.sol_mamba(xe)
        z_i = self.irr_mamba(xe)

        out = z_h + z_s + z_i
        out = self.out_proj(out)

        # 如果原始输入是 2D，则去掉 batch 维
        if out.shape[0] == 1:
            out = out.squeeze(0)

        return out








# batch_size = 4       # 样本数量
# seq_len = 10         # 时间步或节点数
# in_channels = 32     # 输入特征维度

# # 随机输入张量 (batch, seq_len, dim)
# x = torch.randn(batch_size, seq_len, in_channels).cuda()

# # 模拟邻接矩阵 (这里不参与计算，只传入)
# Ld = torch.eye(seq_len).cuda()
# Lu = torch.eye(seq_len).cuda()

# # 创建模型实例
# model = CCCN_Mamba(in_channels=in_channels, n_layers=3, dropout=0.1, last_act=True).cuda()


# # 前向传播
# out = model(x, Ld, Lu)

# # 打印输出形状与数值检查
# print("✅ 输入形状:", x.shape)
# print("✅ 输出形状:", out.shape)
# print("✅ 输出张量示例:")
# print(out[0, :3, :5])  # 打印第一个样本前3个时间步、前5维特征

# # 验证输出维度是否一致
# assert out.shape == (batch_size, seq_len, in_channels), \
#     f"Output shape mismatch: expected {(batch_size, seq_len, in_channels)}, got {out.shape}"

# print("\n🎉 测试通过！CCCN_Mamba 模型运行正常。")