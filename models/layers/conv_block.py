"""高频分支相关模块。

这个文件主要服务于 LH / HL / HH 三个高频子带，核心逻辑包括：
1. 高频分支的上下采样；
2. 单个高频块 WaveletHFBlock（方向专家 + 各向同性分支 + LL 引导门控）；
3. 三个高频子带之间的 CrossBandMix；
4. 一个完整 stage 的高频处理流程 WaveletHFStage。

为了更方便地做消融，本文件支持两类关键开关：
- enable_ll_guidance : 是否让高频块接收 LL 引导（对应 No LL-guided HF）
- enable_cross_band_mix : 是否做子带间 CrossBandMix（对应 No CrossBandMix）
"""

from typing import Optional

import torch
import torch.nn as nn

from models.layers.common import ConvMLP, DropPath, LayerNorm2d
from models.layers.snr_aware import SNRAdapter


class GRN(nn.Module):
    """Global Response Normalization。

    这是 ConvNeXtV2 里常见的小模块，用来平衡不同通道的响应幅值。
    当前文件里它主要作为 ConvNeXtV2Block 的一个组成部分保留。
    """

    def __init__(self, dim):
        super().__init__()
        self.gamma = nn.Parameter(torch.zeros(1, 1, 1, dim))
        self.beta = nn.Parameter(torch.zeros(1, 1, 1, dim))

    def forward(self, x):
        gx = torch.norm(x, p=2, dim=(1, 2), keepdim=True)
        nx = gx / (gx.mean(dim=-1, keepdim=True) + 1e-6)
        return self.gamma * (x * nx) + self.beta + x


class ConvNeXtV2Block(nn.Module):
    """保留的卷积块实现。

    当前主模型并没有强依赖它，但作为候选 baseline / 轻量替换块保留。
    你后续如果想把某些分支替换成纯卷积版本，可以直接复用。
    """

    def __init__(self, dim, drop_path=0.0, use_snr_adapt=False, snr_embed_dim=64):
        super().__init__()
        self.dwconv = nn.Conv2d(dim, dim, kernel_size=7, padding=3, groups=dim)
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.pwconv1 = nn.Linear(dim, 4 * dim)
        self.act = nn.GELU()
        self.grn = GRN(4 * dim)
        self.pwconv2 = nn.Linear(4 * dim, dim)
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        self.snr_adapter = SNRAdapter(dim, snr_embed_dim, mode='se') if use_snr_adapt else None

        nn.init.zeros_(self.pwconv2.weight)
        if self.pwconv2.bias is not None:
            nn.init.zeros_(self.pwconv2.bias)

    def forward(self, x, snr_feat=None):
        residual = x
        x = self.dwconv(x)
        x = x.permute(0, 2, 3, 1)
        x = self.norm(x)
        x = self.pwconv1(x)
        x = self.act(x)
        x = self.grn(x)
        x = self.pwconv2(x)
        x = x.permute(0, 3, 1, 2)
        if self.snr_adapter is not None and snr_feat is not None:
            x = self.snr_adapter(x, snr_feat)
        return residual + self.drop_path(x)


class HH_Downsample(nn.Module):
    """高频子带下采样模块。"""

    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.norm = LayerNorm2d(in_dim)
        self.down = nn.Conv2d(in_dim, out_dim, kernel_size=2, stride=2)

    def forward(self, x):
        return self.down(self.norm(x))


class HH_Upsample(nn.Module):
    """高频子带上采样模块。"""

    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(in_dim, out_dim * 4, kernel_size=1, bias=False),
            nn.PixelShuffle(2),
        )

    def forward(self, x):
        return self.body(x)


class OrientedExpert(nn.Module):
    """方向专家分支。

    不同子带对应不同的方向统计：
    - LH：更偏垂直结构
    - HL：更偏水平结构
    - HH：更偏对角/细碎纹理

    所以这里给不同 orientation 选择不同卷积核形状。
    """

    def __init__(self, dim: int, orientation: str):
        super().__init__()
        if orientation == 'lh':
            kernel_1, kernel_2 = (7, 1), (1, 5)
            pad_1, pad_2 = (3, 0), (0, 2)
        elif orientation == 'hl':
            kernel_1, kernel_2 = (1, 7), (5, 1)
            pad_1, pad_2 = (0, 3), (2, 0)
        else:
            kernel_1, kernel_2 = (5, 5), (3, 3)
            pad_1, pad_2 = (2, 2), (2, 2)

        dilation_2 = 2 if orientation == 'hh' else 1
        self.net = nn.Sequential(
            nn.Conv2d(dim, dim, kernel_size=kernel_1, padding=pad_1, groups=dim, bias=True),
            nn.GELU(),
            nn.Conv2d(dim, dim, kernel_size=kernel_2, padding=pad_2, dilation=dilation_2, groups=dim, bias=True),
            nn.GELU(),
            nn.Conv2d(dim, dim, kernel_size=1, bias=True),
        )
        nn.init.zeros_(self.net[-1].weight)
        if self.net[-1].bias is not None:
            nn.init.zeros_(self.net[-1].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TripleBranchGate(nn.Module):
    """三个候选分支的门控融合器。

    输入三个分支：
    - oriented : 方向专家分支输出
    - isotropic: 普通局部卷积分支输出
    - guide    : 来自 LL 的引导特征

    输出三个对应的门值，范围在 0~1。
    """

    def __init__(self, dim: int, reduction: int = 8):
        super().__init__()
        hidden = max((dim * 3) // reduction, 16)
        self.dim = dim
        self.net = nn.Sequential(
            nn.Linear(dim * 3, hidden),
            nn.GELU(),
            nn.Linear(hidden, dim * 3),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, oriented, isotropic, guide, bias: Optional[torch.Tensor] = None):
        pooled = torch.cat([
            oriented.mean(dim=(2, 3)),
            isotropic.mean(dim=(2, 3)),
            guide.mean(dim=(2, 3)),
        ], dim=1)
        gates = self.net(pooled)
        if bias is not None:
            gates = gates + bias
        gates = gates.view(pooled.size(0), 3, self.dim).unsqueeze(-1).unsqueeze(-1)
        return torch.sigmoid(gates)


class WaveletHFBlock(nn.Module):
    """单个高频块。

    输入：
        x       : 当前某个高频子带特征 [B, C, H, W]
        ll_feat : 当前同尺度 LL 特征 [B, C_ll, H, W]
        snr_feat: SNR 嵌入 [B, D] 或 None

    核心流程：
        1. 对当前子带做归一化和可选的 SNR 调制；
        2. 用 oriented 分支提取方向相关信息；
        3. 用 isotropic 分支提取方向无关的局部信息；
        4. 用 LL 特征生成 guide 分支；
        5. 三者门控融合，再接一个轻量 FFN。

    消融开关：
        enable_ll_guidance=False 时，guide 分支不再使用 LL 特征，而是退化为零引导。
    """

    def __init__(
        self,
        dim: int,
        ll_dim: int,
        orientation: str,
        use_snr_adapt: bool = False,
        snr_embed_dim: int = 64,
        drop_path: float = 0.0,
        mlp_ratio: float = 1.5,
        gate_reduction: int = 8,
        enable_ll_guidance: bool = True,
    ):
        super().__init__()
        self.enable_ll_guidance = bool(enable_ll_guidance)

        self.norm = LayerNorm2d(dim)
        self.guide_proj = nn.Conv2d(ll_dim, dim, kernel_size=1, bias=True) if self.enable_ll_guidance else None
        self.oriented = OrientedExpert(dim, orientation=orientation)
        self.isotropic = nn.Sequential(
            nn.Conv2d(dim, dim, kernel_size=5, padding=2, groups=dim, bias=True),
            nn.GELU(),
            nn.Conv2d(dim, dim, kernel_size=1, bias=True),
        )
        nn.init.zeros_(self.isotropic[-1].weight)
        if self.isotropic[-1].bias is not None:
            nn.init.zeros_(self.isotropic[-1].bias)

        self.gate = TripleBranchGate(dim, reduction=gate_reduction)
        self.ffn = ConvMLP(dim, hidden_dim=max(int(dim * mlp_ratio), dim), zero_init_last=True)
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        self.snr_adapter = SNRAdapter(dim, snr_embed_dim, mode='film') if use_snr_adapt else None
        self.snr_gate = nn.Linear(snr_embed_dim, dim * 3) if use_snr_adapt else None
        if self.snr_gate is not None:
            nn.init.zeros_(self.snr_gate.weight)
            nn.init.zeros_(self.snr_gate.bias)

    def _build_guide(self, h: torch.Tensor, ll_feat: torch.Tensor) -> torch.Tensor:
        """生成 guide 分支。

        - 正常模式：用 LL 特征投影到当前高频通道维度；
        - 消融模式：返回全零张量，表示不使用 LL 引导。
        """
        if self.enable_ll_guidance and self.guide_proj is not None:
            return self.guide_proj(ll_feat)
        return torch.zeros_like(h)

    def forward(self, x: torch.Tensor, ll_feat: torch.Tensor, snr_feat: Optional[torch.Tensor] = None) -> torch.Tensor:
        h = self.norm(x)
        if self.snr_adapter is not None and snr_feat is not None:
            h = self.snr_adapter(h, snr_feat)

        guide = self._build_guide(h, ll_feat)
        oriented = self.oriented(h)
        isotropic = self.isotropic(h)

        bias = self.snr_gate(snr_feat) if (self.snr_gate is not None and snr_feat is not None) else None
        gates = self.gate(oriented, isotropic, guide, bias=bias)

        out = gates[:, 0] * oriented + gates[:, 1] * isotropic + gates[:, 2] * guide
        out = out + self.ffn(out)
        return x + self.drop_path(out)


class CrossBandMix(nn.Module):
    """LH / HL / HH 三个子带之间的轻量信息交互模块。"""

    def __init__(self, band_dim: int):
        super().__init__()
        total = band_dim * 3
        self.mix = nn.Sequential(
            nn.Conv2d(total, total, kernel_size=1, bias=True),
            nn.GELU(),
            nn.Conv2d(total, total, kernel_size=3, padding=1, groups=3, bias=True),
            nn.GELU(),
            nn.Conv2d(total, total, kernel_size=1, bias=True),
        )
        nn.init.zeros_(self.mix[-1].weight)
        if self.mix[-1].bias is not None:
            nn.init.zeros_(self.mix[-1].bias)

    def forward(self, lh: torch.Tensor, hl: torch.Tensor, hh: torch.Tensor):
        fused = torch.cat([lh, hl, hh], dim=1)
        fused = fused + self.mix(fused)
        return torch.chunk(fused, 3, dim=1)


class WaveletHFStage(nn.Module):
    """一个完整的高频 stage。

    每个 stage 做的事：
        1. LH / HL / HH 三个子带分别过若干个 WaveletHFBlock；
        2. 每层 block 后可选执行一次 CrossBandMix。

    参数：
        band_dim: 单个子带的通道数
        ll_dim:   同尺度 LL 特征通道数
        depth:    当前 stage 内 block 个数
        enable_ll_guidance: 是否启用 LL-guided 高频恢复
        enable_cross_band_mix: 是否启用子带间交互
    """

    def __init__(
        self,
        band_dim: int,
        ll_dim: int,
        depth: int,
        use_snr_adapt: bool = False,
        snr_embed_dim: int = 64,
        mlp_ratio: float = 1.5,
        gate_reduction: int = 8,
        enable_ll_guidance: bool = True,
        enable_cross_band_mix: bool = True,
    ):
        super().__init__()
        self.enable_cross_band_mix = bool(enable_cross_band_mix)

        self.blocks_lh = nn.ModuleList([
            WaveletHFBlock(
                band_dim,
                ll_dim,
                'lh',
                use_snr_adapt,
                snr_embed_dim,
                mlp_ratio=mlp_ratio,
                gate_reduction=gate_reduction,
                enable_ll_guidance=enable_ll_guidance,
            )
            for _ in range(depth)
        ])
        self.blocks_hl = nn.ModuleList([
            WaveletHFBlock(
                band_dim,
                ll_dim,
                'hl',
                use_snr_adapt,
                snr_embed_dim,
                mlp_ratio=mlp_ratio,
                gate_reduction=gate_reduction,
                enable_ll_guidance=enable_ll_guidance,
            )
            for _ in range(depth)
        ])
        self.blocks_hh = nn.ModuleList([
            WaveletHFBlock(
                band_dim,
                ll_dim,
                'hh',
                use_snr_adapt,
                snr_embed_dim,
                mlp_ratio=mlp_ratio,
                gate_reduction=gate_reduction,
                enable_ll_guidance=enable_ll_guidance,
            )
            for _ in range(depth)
        ])
        self.cross_mix = CrossBandMix(band_dim) if self.enable_cross_band_mix else None

    def forward(self, lh, hl, hh, ll_feat, snr_feat=None):
        for blk_lh, blk_hl, blk_hh in zip(self.blocks_lh, self.blocks_hl, self.blocks_hh):
            lh = blk_lh(lh, ll_feat, snr_feat)
            hl = blk_hl(hl, ll_feat, snr_feat)
            hh = blk_hh(hh, ll_feat, snr_feat)
            if self.cross_mix is not None:
                lh, hl, hh = self.cross_mix(lh, hl, hh)
        return lh, hl, hh
