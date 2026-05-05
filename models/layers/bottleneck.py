"""bottleneck 层：负责把编码器特征压缩到传输 latent，并在解码端展开回来。"""

from typing import Optional, Tuple

import torch
import torch.nn as nn

from models.layers.common import ChannelGate, LayerNorm2d


class ProgressiveLatentSplit:
    """按 base/enhancement 两部分切分 latent 通道。"""

    @staticmethod
    def split_channels(total_dim: int, base_ratio: float) -> Tuple[int, int]:
        base_dim = max(1, int(round(total_dim * base_ratio)))
        # 保证 enhancement 至少还能留 1 个通道（如果 total_dim > 1）。
        base_dim = min(base_dim, total_dim - 1) if total_dim > 1 else 1
        enh_dim = total_dim - base_dim
        return base_dim, enh_dim


class LiteFusionGate(nn.Module):
    """轻量融合门。

    主要用于 bottleneck decoder 中，决定 enhancement 分量对 base 分量的补充强度。
    """

    def __init__(self, hidden_dim: int, reduction: int = 8):
        super().__init__()
        inner = max(hidden_dim // reduction, 16)
        self.net = nn.Sequential(
            nn.Linear(hidden_dim * 2, inner),
            nn.GELU(),
            nn.Linear(inner, hidden_dim),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, base_feat: torch.Tensor, enh_feat: torch.Tensor, bias: Optional[torch.Tensor] = None):
        pooled = torch.cat([base_feat.mean(dim=(2, 3)), enh_feat.mean(dim=(2, 3))], dim=1)
        gate = self.net(pooled)
        if bias is not None:
            gate = gate + bias
        return torch.sigmoid(gate).view(base_feat.size(0), -1, 1, 1)


class BottleneckEncoder(nn.Module):
    """编码端 bottleneck。

    功能：
    - 把 encoder 输出特征压缩成更适合通过信道传输的 latent；
    - latent 分成 base / enhancement 两部分；
    - enhancement 再通过一个 mask 控制其有效性。
    """

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        use_snr_adapt: bool = False,
        snr_embed_dim: int = 64,
        hidden_ratio: float = 0.6,
        gate_reduction: int = 4,
        base_ratio: float = 0.75,
    ):
        super().__init__()
        self.use_snr_adapt = use_snr_adapt
        self.base_dim, self.enh_dim = ProgressiveLatentSplit.split_channels(out_dim, base_ratio)
        hidden_dim = max(int(in_dim * hidden_ratio), out_dim * 6, 64)

        self.shortcut = nn.Conv2d(in_dim, self.base_dim, kernel_size=1, bias=False)
        self.pre_norm = LayerNorm2d(in_dim)
        self.in_proj = nn.Conv2d(in_dim, hidden_dim, kernel_size=1, bias=True)
        self.dw_conv = nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, padding=1, groups=hidden_dim, bias=True)
        self.mix = nn.Conv2d(hidden_dim, hidden_dim, kernel_size=1, bias=True)
        self.act = nn.GELU()
        self.gate = ChannelGate(hidden_dim, reduction=gate_reduction)

        # 输出分成 base 和 enhancement 两部分。
        self.base_head = nn.Conv2d(hidden_dim, self.base_dim, kernel_size=1, bias=True)
        self.enh_head = nn.Conv2d(hidden_dim, self.enh_dim, kernel_size=1, bias=True) if self.enh_dim > 0 else None
        self.mask_head = (
            nn.Sequential(
                nn.Conv2d(hidden_dim, max(hidden_dim // 6, 16), kernel_size=1, bias=True),
                nn.GELU(),
                nn.Conv2d(max(hidden_dim // 6, 16), self.enh_dim, kernel_size=1, bias=True),
            ) if self.enh_dim > 0 else None
        )

        if self.use_snr_adapt:
            self.snr_affine = nn.Linear(snr_embed_dim, hidden_dim * 2)
            self.mask_bias = nn.Linear(snr_embed_dim, self.enh_dim) if self.enh_dim > 0 else None
        else:
            self.snr_affine = None
            self.mask_bias = None

        # 零初始化输出头，让训练初期更接近 shortcut。
        nn.init.zeros_(self.base_head.weight)
        if self.base_head.bias is not None:
            nn.init.zeros_(self.base_head.bias)
        if self.enh_head is not None:
            nn.init.zeros_(self.enh_head.weight)
            if self.enh_head.bias is not None:
                nn.init.zeros_(self.enh_head.bias)

    def _apply_snr_affine(self, x: torch.Tensor, snr_feat: Optional[torch.Tensor]) -> torch.Tensor:
        """用 SNR embedding 对特征做仿射调制。"""
        if self.snr_affine is None or snr_feat is None:
            return x
        gamma, beta = self.snr_affine(snr_feat).chunk(2, dim=1)
        return x * (1.0 + gamma.view(x.size(0), -1, 1, 1)) + beta.view(x.size(0), -1, 1, 1)

    def forward(self, x: torch.Tensor, snr_feat: Optional[torch.Tensor] = None) -> torch.Tensor:
        residual_base = self.shortcut(x)
        h = self.pre_norm(x)
        h = self.in_proj(h)
        h = self._apply_snr_affine(h, snr_feat)
        h = self.act(h)
        h = self.dw_conv(h)
        h = self.act(h)
        h = self.mix(h)
        h = self.gate(h)

        base = residual_base + self.base_head(h)
        if self.enh_dim <= 0:
            return base

        enh = self.enh_head(h)
        mask_logits = self.mask_head(h)
        if self.mask_bias is not None and snr_feat is not None:
            mask_logits = mask_logits + self.mask_bias(snr_feat).view(x.size(0), -1, 1, 1)
        mask = torch.sigmoid(mask_logits)
        enh = enh * mask
        return torch.cat([base, enh], dim=1)


class BottleneckDecoder(nn.Module):
    """解码端 bottleneck。

    功能：
    - 把通过信道后的 latent 还原回 decoder 需要的特征维度；
    - base 分量作为主干，enhancement 分量做可选补充。
    """

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        use_snr_adapt: bool = False,
        snr_embed_dim: int = 64,
        hidden_ratio: float = 0.6,
        gate_reduction: int = 4,
        base_ratio: float = 0.75,
    ):
        super().__init__()
        self.use_snr_adapt = use_snr_adapt
        self.base_dim, self.enh_dim = ProgressiveLatentSplit.split_channels(in_dim, base_ratio)
        hidden_dim = max(int(out_dim * hidden_ratio), in_dim * 6, 64)

        self.base_proj = nn.Conv2d(self.base_dim, hidden_dim, kernel_size=1, bias=True)
        self.enh_proj = nn.Conv2d(self.enh_dim, hidden_dim, kernel_size=1, bias=True) if self.enh_dim > 0 else None
        self.pre_norm = LayerNorm2d(hidden_dim)
        self.dw_conv = nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, padding=1, groups=hidden_dim, bias=True)
        self.mix = nn.Conv2d(hidden_dim, hidden_dim, kernel_size=1, bias=True)
        self.act = nn.GELU()
        self.gate = ChannelGate(hidden_dim, reduction=gate_reduction)
        self.out_proj = nn.Conv2d(hidden_dim, out_dim, kernel_size=1, bias=True)
        self.shortcut = nn.Conv2d(self.base_dim, out_dim, kernel_size=1, bias=False)
        self.fusion_gate = LiteFusionGate(hidden_dim, reduction=8) if self.enh_dim > 0 else None

        if self.use_snr_adapt:
            self.snr_affine = nn.Linear(snr_embed_dim, hidden_dim * 2)
            self.fusion_bias = nn.Linear(snr_embed_dim, hidden_dim) if self.enh_dim > 0 else None
        else:
            self.snr_affine = None
            self.fusion_bias = None

        nn.init.zeros_(self.out_proj.weight)
        if self.out_proj.bias is not None:
            nn.init.zeros_(self.out_proj.bias)

    def _apply_snr_affine(self, x: torch.Tensor, snr_feat: Optional[torch.Tensor]) -> torch.Tensor:
        if self.snr_affine is None or snr_feat is None:
            return x
        gamma, beta = self.snr_affine(snr_feat).chunk(2, dim=1)
        return x * (1.0 + gamma.view(x.size(0), -1, 1, 1)) + beta.view(x.size(0), -1, 1, 1)

    def forward(self, x: torch.Tensor, snr_feat: Optional[torch.Tensor] = None) -> torch.Tensor:
        if self.enh_dim > 0:
            x_base, x_enh = torch.split(x, [self.base_dim, self.enh_dim], dim=1)
        else:
            x_base, x_enh = x, None

        base_feat = self.base_proj(x_base)
        if self.enh_proj is not None and x_enh is not None:
            enh_feat = self.enh_proj(x_enh)
            bias = self.fusion_bias(snr_feat) if (self.fusion_bias is not None and snr_feat is not None) else None
            gate = self.fusion_gate(base_feat, enh_feat, bias=bias)
            h = base_feat + gate * enh_feat
        else:
            h = base_feat

        h = self.pre_norm(h)
        h = self._apply_snr_affine(h, snr_feat)
        h = self.dw_conv(h)
        h = self.act(h)
        h = self.mix(h)
        h = self.gate(h)
        return self.shortcut(x_base) + self.out_proj(h)
