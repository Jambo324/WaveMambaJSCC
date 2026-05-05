"""解码器：把信道后的低频 / 高频 latent 还原回图像。

整体流程与编码器大体镜像：
1. 输入来自 bottleneck + 信道之后的 LL / HH latent；
2. LL 走低频主干，HH 被拆回 LH / HL / HH 三个子带；
3. 每个 stage 可选做高低频交互；
4. 最终预测 LL / LH / HL / HH 四个子带；
5. 通过 IDWT 把四个子带还原成 RGB 图像；
6. 可选追加一个很轻量的 refinement 头。

本文件支持的关键消融：
- dec_ll_stage_types 支持 local / global / hybrid；
- enable_cross_stage 控制是否启用解码端跨频交互；
- enable_ll_guided_hf 控制高频块是否接收 LL 引导；
- enable_cross_band_mix 控制高频子带协同；
- enable_idwt_refine 控制 IDWT 之后的轻量 refinement。
"""

from typing import Tuple

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from models.config_utils import expand_per_stage, get_feature_snr_adapt, get_model_switches, resolve_stage_modes
from models.layers.common import ResidualProjector
from models.layers.conv_block import HH_Upsample, WaveletHFStage
from models.layers.dwt import IDWT
from models.layers.mamba_block import VMambaBlock


class PatchUpsample(nn.Module):
    """把低频特征上采样到更高分辨率 stage。"""

    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.norm = nn.LayerNorm(in_dim)
        self.expand = nn.Linear(in_dim, out_dim * 4, bias=False)
        self.pixel_shuffle = nn.PixelShuffle(2)

    def forward(self, x):
        b, c, h, w = x.shape
        x = x.permute(0, 2, 3, 1).contiguous()
        x = self.norm(x)
        x = self.expand(x)
        x = x.permute(0, 3, 1, 2).contiguous()
        return self.pixel_shuffle(x)


class LLHHCrossStage(nn.Module):
    """解码器里的低频/高频双向交互模块。"""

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
    """关闭跨频交互时的占位模块。"""

    def forward(self, x_ll: torch.Tensor, bands: Tuple[torch.Tensor, torch.Tensor, torch.Tensor]):
        return x_ll, bands


class LightweightRefine(nn.Module):
    """IDWT 之后的轻量细化头。

    作用：
    - 在整体重建完成后做一个很小的像素级补偿；
    - 参数量非常小，但常常能补掉一点细节误差。
    """

    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(3, 12, kernel_size=3, padding=1, bias=True),
            nn.GELU(),
            nn.Conv2d(12, 3, kernel_size=3, padding=1, bias=True),
        )
        nn.init.zeros_(self.body[-1].weight)
        if self.body[-1].bias is not None:
            nn.init.zeros_(self.body[-1].bias)

    def forward(self, x):
        return x + self.body(x)


class HHFusionHead(nn.Module):
    """融合高频预测与低频引导后的高频细化头。"""

    def __init__(self):
        super().__init__()
        self.fuse = nn.Sequential(
            nn.Conv2d(18, 24, kernel_size=3, padding=1, bias=True),
            nn.GELU(),
            nn.Conv2d(24, 9, kernel_size=3, padding=1, bias=True),
        )
        nn.init.zeros_(self.fuse[-1].weight)
        if self.fuse[-1].bias is not None:
            nn.init.zeros_(self.fuse[-1].bias)

    def forward(self, hh_pred_all, ll_guide):
        return hh_pred_all + self.fuse(torch.cat([hh_pred_all, ll_guide], dim=1))


class WaveMambaSplitDecoder(nn.Module):
    """完整解码器。

    输入：
        x_ll     : 低频 latent 特征 [B, C_ll, H/8, W/8]
        x_hh     : 高频 latent 特征 [B, C_hh, H/8, W/8]
        snr_feat : [B, D] 或 None

    输出：
        x_rec       : 重建图像 [B, 3, H, W]
        ll_pred     : 预测出的 LL 子带，用于联合频域监督
        hh_pred_all : 未融合高频预测 [B, 9, H/2, W/2]
        hh_fused_all: 融合后的高频预测 [B, 9, H/2, W/2]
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
        self.enable_idwt_refine = switches['enable_idwt_refine']
        snr_embed_dim = model_cfg.get('snr_embed_dim', 64)

        # 解码器的维度通常是编码器配置的反向镜像。
        enc_ll_dims = model_cfg.get('ll_dims', [96, 192, 384])
        enc_ll_depths = model_cfg.get('ll_depths', [2, 2, 4])
        enc_hh_dims = model_cfg.get('hh_dims', [48, 96, 192])
        enc_hh_depths = model_cfg.get('hh_depths', [2, 2, 2])
        enc_windows = model_cfg.get('ll_window_sizes', [8, 0, 0])

        self.ll_dims = list(reversed(enc_ll_dims))
        self.ll_depths = model_cfg.get('dec_ll_depths', list(reversed(enc_ll_depths)))
        self.hh_dims = list(reversed(enc_hh_dims))
        self.hh_depths = model_cfg.get('dec_hh_depths', list(reversed(enc_hh_depths)))
        self.ll_window_sizes = model_cfg.get('dec_ll_window_sizes', list(reversed(enc_windows)))
        self.ll_local_kernel = int(model_cfg.get('ll_local_kernel', 5))
        self.directional_mode = model_cfg.get('directional_ssm_mode', model_cfg.get('directional_ssm', '4way'))

        self.hh_band_dims = [dim // 3 for dim in self.hh_dims]
        self.num_stages = len(self.ll_dims)
        assert self.num_stages == len(self.ll_depths) == len(self.hh_depths)

        self.ll_stage_types = resolve_stage_modes(model_cfg, 'dec_ll_stage_types', self.num_stages, default='hybrid')
        self.ll_mlp_ratios = expand_per_stage(model_cfg.get('dec_ll_mlp_ratios', 1.5), self.num_stages)
        self.hh_mlp_ratios = expand_per_stage(model_cfg.get('dec_hh_mlp_ratios', 1.5), self.num_stages)
        self.ll_branch_gate_reduction = int(model_cfg.get('ll_branch_gate_reduction', 8))
        self.ll_directional_aggr_reduction = int(model_cfg.get('ll_directional_aggr_reduction', 8))
        self.hh_gate_reduction = int(model_cfg.get('hh_gate_reduction', 8))

        self.ll_input_dim = self.ll_dims[0]
        self.hh_input_dim = self.hh_dims[0]

        self.ll_stages = nn.ModuleList()
        self.hh_stages = nn.ModuleList()
        self.cross_stages = nn.ModuleList()
        self.ll_up = nn.ModuleList()
        self.lh_up = nn.ModuleList()
        self.hl_up = nn.ModuleList()
        self.hh_up = nn.ModuleList()

        for i in range(self.num_stages):
            self.ll_stages.append(nn.ModuleList([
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
            ]))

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
                self.ll_up.append(PatchUpsample(self.ll_dims[i], self.ll_dims[i + 1]))
                self.lh_up.append(HH_Upsample(self.hh_band_dims[i], self.hh_band_dims[i + 1]))
                self.hl_up.append(HH_Upsample(self.hh_band_dims[i], self.hh_band_dims[i + 1]))
                self.hh_up.append(HH_Upsample(self.hh_band_dims[i], self.hh_band_dims[i + 1]))

        # 四个频带各自的预测头。
        self.head_ll = nn.Conv2d(self.ll_dims[-1], 3, kernel_size=3, stride=1, padding=1)
        self.head_lh = nn.Conv2d(self.hh_band_dims[-1], 3, kernel_size=3, stride=1, padding=1)
        self.head_hl = nn.Conv2d(self.hh_band_dims[-1], 3, kernel_size=3, stride=1, padding=1)
        self.head_hh = nn.Conv2d(self.hh_band_dims[-1], 3, kernel_size=3, stride=1, padding=1)

        # 用 LL 特征生成一个 9 通道 guide（对应 3 个高频子带，每个 3 通道）。
        self.ll_to_hh_guide = nn.Conv2d(self.ll_dims[-1], 9, kernel_size=1, bias=True)
        self.hh_fusion = HHFusionHead()
        self.idwt = IDWT()
        self.idwt_refinement = LightweightRefine() if self.enable_idwt_refine else nn.Identity()
        self._init_stable_heads()

    def _init_stable_heads(self):
        nn.init.zeros_(self.ll_to_hh_guide.weight)
        if self.ll_to_hh_guide.bias is not None:
            nn.init.zeros_(self.ll_to_hh_guide.bias)

    def _run_ll_block(self, blk, x_ll, snr_feat):
        if self.use_grad_checkpoint and self.training:
            return checkpoint(lambda inp: blk(inp, snr_feat), x_ll, use_reentrant=False)
        return blk(x_ll, snr_feat)

    def _run_hh_stage(self, stage, x_lh, x_hl, x_hh, x_ll, snr_feat):
        if self.use_grad_checkpoint and self.training:
            return checkpoint(lambda a, b, c, d: stage(a, b, c, d, snr_feat), x_lh, x_hl, x_hh, x_ll, use_reentrant=False)
        return stage(x_lh, x_hl, x_hh, x_ll, snr_feat)

    def forward(self, x_ll, x_hh, snr_feat=None, clamp_output=False):
        assert x_ll.shape[1] == self.ll_input_dim, f'Decoder expected x_ll channels={self.ll_input_dim}, got {x_ll.shape[1]}'
        assert x_hh.shape[1] == self.hh_input_dim, f'Decoder expected x_hh channels={self.hh_input_dim}, got {x_hh.shape[1]}'

        # 把整体高频 latent 拆回三子带。
        x_lh, x_hl, x_hh_band = torch.chunk(x_hh, 3, dim=1)

        for i in range(self.num_stages):
            for blk in self.ll_stages[i]:
                x_ll = self._run_ll_block(blk, x_ll, snr_feat)

            x_lh, x_hl, x_hh_band = self._run_hh_stage(self.hh_stages[i], x_lh, x_hl, x_hh_band, x_ll, snr_feat)
            x_ll, (x_lh, x_hl, x_hh_band) = self.cross_stages[i](x_ll, (x_lh, x_hl, x_hh_band))

            if i < self.num_stages - 1:
                x_ll = self.ll_up[i](x_ll)
                x_lh = self.lh_up[i](x_lh)
                x_hl = self.hl_up[i](x_hl)
                x_hh_band = self.hh_up[i](x_hh_band)

        # 频带预测。
        ll_pred = self.head_ll(x_ll)
        lh_pred = self.head_lh(x_lh)
        hl_pred = self.head_hl(x_hl)
        hh_pred = self.head_hh(x_hh_band)
        hh_pred_all = torch.cat([lh_pred, hl_pred, hh_pred], dim=1)

        # 用低频结构生成高频 guide，再做一次融合补偿。
        ll_guide = self.ll_to_hh_guide(x_ll)
        hh_fused_all = self.hh_fusion(hh_pred_all, ll_guide)
        lh_fused, hl_fused, hh_fused = torch.chunk(hh_fused_all, 3, dim=1)

        # IDWT 把四个子带重新合成为 RGB 图像。
        x_rec_raw = self.idwt(ll_pred, lh_fused, hl_fused, hh_fused)
        x_rec = self.idwt_refinement(x_rec_raw)

        if clamp_output:
            x_rec = torch.clamp(x_rec, 0.0, 1.0)
        return x_rec, ll_pred, hh_pred_all, hh_fused_all
