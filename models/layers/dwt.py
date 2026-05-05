"""小波变换相关模块。"""

import torch
import torch.nn as nn


class DWT(nn.Module):
    """单级 Haar 离散小波变换。

    输入：
        x [B, C, H, W]

    输出：
        LL, LH, HL, HH
        每个子带的形状都是 [B, C, H/2, W/2]
    """

    def __init__(self):
        super().__init__()
        self.requires_grad = False

    def forward(self, x):
        # 先按行做 2 倍降采样，并顺手乘上 1/2，便于后面的 Haar 组合。
        x01 = x[:, :, 0::2, :] / 2
        x02 = x[:, :, 1::2, :] / 2

        # 再按列拆成四个 2x2 子块：
        # x1 = 左上, x2 = 左下, x3 = 右上, x4 = 右下
        x1 = x01[:, :, :, 0::2]
        x2 = x02[:, :, :, 0::2]
        x3 = x01[:, :, :, 1::2]
        x4 = x02[:, :, :, 1::2]

        # Haar 小波公式。
        x_LL = x1 + x2 + x3 + x4
        x_LH = x1 + x3 - x2 - x4  # 更偏垂直方向高频
        x_HL = x1 + x2 - x3 - x4  # 更偏水平方向高频
        x_HH = x1 - x2 - x3 + x4  # 对角高频

        return x_LL, x_LH, x_HL, x_HH


class IDWT(nn.Module):
    """单级 Haar 逆小波变换。"""

    def __init__(self):
        super().__init__()
        self.requires_grad = False

    def forward(self, ll, lh, hl, hh):
        # 根据前向 Haar 公式反推四个位置块。
        x1 = (ll + lh + hl + hh) / 2  # Top-Left
        x2 = (ll - lh + hl - hh) / 2  # Bottom-Left
        x3 = (ll + lh - hl - hh) / 2  # Top-Right
        x4 = (ll - lh - hl + hh) / 2  # Bottom-Right

        # 再交错回原始大图。
        b, c, h_half, w_half = ll.shape
        h, w = h_half * 2, w_half * 2
        x_recon = torch.zeros(b, c, h, w, device=ll.device, dtype=ll.dtype)
        x_recon[:, :, 0::2, 0::2] = x1
        x_recon[:, :, 1::2, 0::2] = x2
        x_recon[:, :, 0::2, 1::2] = x3
        x_recon[:, :, 1::2, 1::2] = x4
        return x_recon


class DWTForward(nn.Module):
    """训练时用于计算频域监督的多级 DWT。

    参数：
        J: 分解层数。当前训练里一般使用 J=1。
    """

    def __init__(self, J=1, wave='haar'):
        super().__init__()
        self.J = J
        self.wave = wave  # 目前仅实现 Haar，保留字段是为了接口统一。

    def forward(self, x):
        ll = x
        high_freqs = []

        for _ in range(self.J):
            x0 = ll[:, :, 0::2, 0::2]
            x1 = ll[:, :, 0::2, 1::2]
            x2 = ll[:, :, 1::2, 0::2]
            x3 = ll[:, :, 1::2, 1::2]

            ll_next = (x0 + x1 + x2 + x3) * 0.5
            hl = (x0 - x1 + x2 - x3) * 0.5
            lh = (x0 + x1 - x2 - x3) * 0.5
            hh = (x0 - x1 - x2 + x3) * 0.5

            # 与训练代码保持一致，拼接顺序为 [LH, HL, HH]。
            high_freq_tensor = torch.cat([lh, hl, hh], dim=1)
            high_freqs.append(high_freq_tensor)
            ll = ll_next

        return ll, high_freqs
