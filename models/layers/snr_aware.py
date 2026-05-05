"""SNR 条件调制相关模块。"""

import torch
import torch.nn as nn


def build_snr_embedder(snr_embed_dim: int = 64) -> nn.Module:
    """把标量 SNR 映射到高维嵌入向量。"""
    return nn.Sequential(
        nn.Linear(1, snr_embed_dim),
        nn.GELU(),
        nn.Linear(snr_embed_dim, snr_embed_dim),
        nn.GELU(),
    )


class SNRAdapter(nn.Module):
    """利用共享 SNR embedding 对特征做条件调制。

    mode 支持：
        - film : 生成 scale + shift，做 FiLM 调制
        - se   : 生成通道门值
        - bias : 只加偏置
    """

    def __init__(self, dim, snr_embed_dim=64, mode='film'):
        super().__init__()
        self.mode = mode

        if mode == 'film':
            self.linear = nn.Linear(snr_embed_dim, dim * 2)
            nn.init.zeros_(self.linear.weight)
            nn.init.zeros_(self.linear.bias)
            # 初始 scale=1, shift=0，让网络从“几乎不调制”开始学习。
            self.linear.bias.data[:dim] = 1.0
        elif mode == 'se':
            self.linear = nn.Linear(snr_embed_dim, dim)
            nn.init.zeros_(self.linear.weight)
            nn.init.zeros_(self.linear.bias)
        else:
            self.linear = nn.Linear(snr_embed_dim, dim)
            nn.init.zeros_(self.linear.weight)
            nn.init.zeros_(self.linear.bias)

    def forward(self, x, snr_feat):
        if snr_feat is None:
            return x

        if self.mode == 'film':
            params = self.linear(snr_feat)
            scale, shift = torch.chunk(params, 2, dim=1)
            if x.dim() == 4:
                scale = scale.view(x.size(0), -1, 1, 1)
                shift = shift.view(x.size(0), -1, 1, 1)
            else:
                scale = scale.unsqueeze(1)
                shift = shift.unsqueeze(1)
            return x * scale + shift

        if self.mode == 'se':
            gate = 2.0 * torch.sigmoid(self.linear(snr_feat))
            if x.dim() == 4:
                gate = gate.view(x.size(0), -1, 1, 1)
            else:
                gate = gate.unsqueeze(1)
            return x * gate

        bias = self.linear(snr_feat)
        if x.dim() == 4:
            bias = bias.view(x.size(0), -1, 1, 1)
        else:
            bias = bias.unsqueeze(1)
        return x + bias
