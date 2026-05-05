"""编码器：把输入图像编码成低频 LL latent 和高频 HH latent。

整体流程：
1. 先做一次 DWT，把图像分解成 LL / LH / HL / HH 四个子带；
2. LL 低频走由 VMambaBlock 组成的主干；
3. LH / HL / HH 高频子带走 WaveletHFStage；
4. 每个 stage 后可选做 LL-HH 双向交互；
5. 多个 stage 之间继续下采样，最后输出给 bottleneck。

本文件已经把消融需要的关键开关做进配置：
- ll_stage_types 支持 local / global / hybrid 三种模式；
- enable_cross_stage 控制是否启用 LLHHCrossStage；
- enable_ll_guided_hf 控制高频块是否看 LL 引导；
- enable_cross_band_mix 控制三个高频子带之间是否交互。
"""

from typing import Tuple

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from models.config_utils import expand_per_stage, get_feature_snr_adapt, get_model_switches, resolve_stage_modes
from models.layers.common import LayerNorm2d, ResidualProjector
from models.layers.conv_block import HH_Downsample, WaveletHFStage
from models.layers.dwt import DWT
from models.layers.mamba_block import VMambaBlock


class PatchMerging(nn.Module):
    """把空间尺寸减半，同时把通道数映射到下一 stage。"""

    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.reduction = nn.Linear(4 * in_dim, out_dim, bias=False)
        self.norm = nn.LayerNorm(4 * in_dim)

    def forward(self, x):
        b, c, h, w = x.shape
        assert h % 2 == 0 and w % 2 == 0, f"PatchMerging expects even H/W, got {h}x{w}"

        # 把一个 2x2 patch 展平后拼到通道维。
        x = x.permute(0, 2, 3, 1)
        x0 = x[:, 0::2, 0::2, :]
        x1 = x[:, 1::2, 0::2, :]
        x2 = x[:, 0::2, 1::2, :]
        x3 = x[:, 1::2, 1::2, :]
        x = torch.cat([x0, x1, x2, x3], -1)
        x = self.norm(x)
        x = self.reduction(x)
        return x.permute(0, 3, 1, 2)


class LLHHCrossStage(nn.Module):
    """低频与高频之间的双向交互模块。

    作用：
    - 让高频细节补充低频结构表达；
    - 同时让低频结构反向指导高频子带表示。

    对应消融：No LL–HH Cross-Stage。
    """

    def __init__(self, ll_dim: int, band_dim: int):
        super().__init__()
        total_hh = band_dim * 3
        self.hh_to_ll = ResidualProjector(total_hh, ll_dim)
        self.ll_to_hh = ResidualProjector(ll_dim, total_hh)

    def forward(self, x_ll: torch.Tensor, bands: Tuple[torch.Tensor, torch.Tensor, torch.Tensor]):
        hh_cat = torch.cat(list(bands), dim=1)
        x_ll = x_ll + self.hh_to_ll(hh_cat)
        hh_cat = hh_cat + self.ll_to_hh(x_ll)
        return x_ll, torch.chunk(hh_cat, 3, dim=1)


class CrossStageBypass(nn.Module):
    """当关闭跨频交互时使用的占位模块，输入原样返回。"""

    def forward(self, x_ll: torch.Tensor, bands: Tuple[torch.Tensor, torch.Tensor, torch.Tensor]):
        return x_ll, bands


class WaveMambaEncoder(nn.Module):
    """完整编码器。

    输入：
        x        : [B, 3, H, W]
        snr_feat : [B, D] 或 None

    输出：
        feat_ll  : 低频 latent 特征 [B, C_ll, H/8, W/8]
        feat_hh  : 高频 latent 特征 [B, C_hh, H/8, W/8]

    说明：
        这里的 H/8、W/8 是在默认 3 个 stage 情况下的结果：
        - DWT 先 /2
        - stage 0 -> stage 1 再 /2
        - stage 1 -> stage 2 再 /2
    """

    def __init__(self, config):
        super().__init__()
        model_cfg = config['model']
        switches = get_model_switches(model_cfg)

        self.use_snr_adapt = get_feature_snr_adapt(model_cfg)
        self.use_grad_checkpoint = bool(model_cfg.get('use_grad_checkpoint', False))
        self.enable_cross_stage = switches['enable_cross_stage']
        self.enable_ll_guided_hf = switches['enable_ll_guided_hf']
        self.enable_cross_band_mix = switches['enable_cross_band_mix']
        snr_embed_dim = model_cfg.get('snr_embed_dim', 64)

        # C 是总 latent 通道数，后面会分给 LL 和 HH 两支。
        total_c = int(model_cfg['C'])
        assert total_c % 2 == 0, f"model.C must be even for complex channel mapping, got {total_c}"

        # 这里默认把更多带宽给 LL，因为低频更重要。
        self.C_ll_out = int(total_c * (2 / 3))
        if self.C_ll_out % 2 != 0:
            self.C_ll_out += 1
        self.C_hh_out = total_c - self.C_ll_out
        if self.C_hh_out % 2 != 0:
            self.C_hh_out -= 1
            self.C_ll_out += 1
        assert self.C_ll_out > 0 and self.C_hh_out > 0
        assert self.C_ll_out + self.C_hh_out == total_c

        self.ll_dims = model_cfg.get('ll_dims', [96, 192, 384])
        self.ll_depths = model_cfg.get('ll_depths', [2, 2, 4])
        self.hh_dims = model_cfg.get('hh_dims', [48, 96, 192])
        self.hh_depths = model_cfg.get('hh_depths', [2, 2, 2])
        self.ll_window_sizes = model_cfg.get('ll_window_sizes', [8, 0, 0])
        self.ll_local_kernel = int(model_cfg.get('ll_local_kernel', 5))
        self.directional_mode = model_cfg.get('directional_ssm_mode', model_cfg.get('directional_ssm', '4way'))

        self.num_stages = len(self.ll_dims)
        assert self.num_stages == len(self.ll_depths) == len(self.hh_dims) == len(self.hh_depths)

        # 高频总通道要能均匀分给 LH / HL / HH 三个子带。
        self.hh_band_dims = [dim // 3 for dim in self.hh_dims]
        assert all(b * 3 == d for b, d in zip(self.hh_band_dims, self.hh_dims)), 'hh_dims must be divisible by 3'

        # 低频 stage 模式现在支持 local / global / hybrid。
        self.ll_stage_types = resolve_stage_modes(model_cfg, 'll_stage_types', self.num_stages, default='hybrid')
        self.ll_mlp_ratios = expand_per_stage(model_cfg.get('ll_mlp_ratios', 2.0), self.num_stages)
        self.hh_mlp_ratios = expand_per_stage(model_cfg.get('hh_mlp_ratios', 1.5), self.num_stages)
        self.ll_branch_gate_reduction = int(model_cfg.get('ll_branch_gate_reduction', 8))
        self.ll_directional_aggr_reduction = int(model_cfg.get('ll_directional_aggr_reduction', 8))
        self.hh_gate_reduction = int(model_cfg.get('hh_gate_reduction', 8))

        self.ll_out_dim = self.ll_dims[-1]
        self.hh_out_dim = self.hh_dims[-1]

        # DWT 把原图先分成 4 个频带。
        self.dwt = DWT()

        # LL stem：把低频图映射到主干特征维度。
        self.ll_stem = nn.Sequential(
            nn.Conv2d(3, self.ll_dims[0], 3, 1, 1),
            LayerNorm2d(self.ll_dims[0]),
            nn.GELU(),
        )

        # 三个高频子带分别独立起 stem。
        first_band_dim = self.hh_band_dims[0]
        self.lh_stem = nn.Sequential(nn.Conv2d(3, first_band_dim, 3, 1, 1), nn.GELU())
        self.hl_stem = nn.Sequential(nn.Conv2d(3, first_band_dim, 3, 1, 1), nn.GELU())
        self.hh_stem = nn.Sequential(nn.Conv2d(3, first_band_dim, 3, 1, 1), nn.GELU())

        self.ll_stages = nn.ModuleList()
        self.hh_stages = nn.ModuleList()
        self.cross_stages = nn.ModuleList()
        self.ll_down = nn.ModuleList()
        self.lh_down = nn.ModuleList()
        self.hl_down = nn.ModuleList()
        self.hh_down = nn.ModuleList()

        for i in range(self.num_stages):
            ll_stage = nn.ModuleList([
                VMambaBlock(
                    dim=self.ll_dims[i],
                    use_snr_adapt=self.use_snr_adapt,
                    snr_embed_dim=snr_embed_dim,
                    window_size=int(self.ll_window_sizes[i]) if i < len(self.ll_window_sizes) else 0,
                    local_kernel_size=self.ll_local_kernel,
                    directional_mode=self.directional_mode,
                    mlp_ratio=float(self.ll_mlp_ratios[i]),
                    branch_mode=self.ll_stage_types[i],
                    branch_gate_reduction=self.ll_branch_gate_reduction,
                    aggr_reduction=self.ll_directional_aggr_reduction,
                )
                for _ in range(self.ll_depths[i])
            ])
            self.ll_stages.append(ll_stage)

            self.hh_stages.append(
                WaveletHFStage(
                    band_dim=self.hh_band_dims[i],
                    ll_dim=self.ll_dims[i],
                    depth=self.hh_depths[i],
                    use_snr_adapt=self.use_snr_adapt,
                    snr_embed_dim=snr_embed_dim,
                    mlp_ratio=float(self.hh_mlp_ratios[i]),
                    gate_reduction=self.hh_gate_reduction,
                    enable_ll_guidance=self.enable_ll_guided_hf,
                    enable_cross_band_mix=self.enable_cross_band_mix,
                )
            )

            self.cross_stages.append(
                LLHHCrossStage(self.ll_dims[i], self.hh_band_dims[i]) if self.enable_cross_stage else CrossStageBypass()
            )

            if i < self.num_stages - 1:
                self.ll_down.append(PatchMerging(self.ll_dims[i], self.ll_dims[i + 1]))
                self.lh_down.append(HH_Downsample(self.hh_band_dims[i], self.hh_band_dims[i + 1]))
                self.hl_down.append(HH_Downsample(self.hh_band_dims[i], self.hh_band_dims[i + 1]))
                self.hh_down.append(HH_Downsample(self.hh_band_dims[i], self.hh_band_dims[i + 1]))

    def _run_ll_block(self, blk, x_ll, snr_feat):
        """可选地对低频块启用 gradient checkpoint，减少显存占用。"""
        if self.use_grad_checkpoint and self.training:
            return checkpoint(lambda inp: blk(inp, snr_feat), x_ll, use_reentrant=False)
        return blk(x_ll, snr_feat)

    def _run_hh_stage(self, stage, x_lh, x_hl, x_hh, x_ll, snr_feat):
        if self.use_grad_checkpoint and self.training:
            return checkpoint(lambda a, b, c, d: stage(a, b, c, d, snr_feat), x_lh, x_hl, x_hh, x_ll, use_reentrant=False)
        return stage(x_lh, x_hl, x_hh, x_ll, snr_feat)

    def forward(self, x: torch.Tensor, snr_feat=None):
        h, w = x.shape[-2:]
        assert h % 8 == 0 and w % 8 == 0, f'Input spatial size must be divisible by 8, got {h}x{w}'

        # 第 1 步：物理分频。
        ll, lh, hl, hh = self.dwt(x)

        # 第 2 步：分别映射到低频/高频 stem 特征空间。
        x_ll = self.ll_stem(ll)
        x_lh = self.lh_stem(lh)
        x_hl = self.hl_stem(hl)
        x_hh = self.hh_stem(hh)

        for i in range(self.num_stages):
            # 低频主干 stage。
            for blk in self.ll_stages[i]:
                x_ll = self._run_ll_block(blk, x_ll, snr_feat)

            # 高频子带 stage。
            x_lh, x_hl, x_hh = self._run_hh_stage(self.hh_stages[i], x_lh, x_hl, x_hh, x_ll, snr_feat)

            # 可选的跨频交互。
            x_ll, (x_lh, x_hl, x_hh) = self.cross_stages[i](x_ll, (x_lh, x_hl, x_hh))

            # 进入下一层 stage 前做下采样。
            if i < self.num_stages - 1:
                x_ll = self.ll_down[i](x_ll)
                x_lh = self.lh_down[i](x_lh)
                x_hl = self.hl_down[i](x_hl)
                x_hh = self.hh_down[i](x_hh)

        # 最后把三个高频子带再拼回一个高频 latent 给总模型。
        feat_hh = torch.cat([x_lh, x_hl, x_hh], dim=1)
        return x_ll, feat_hh
