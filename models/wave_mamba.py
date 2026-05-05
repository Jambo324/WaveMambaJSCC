from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.config_utils import get_feature_snr_adapt, get_power_allocator_switches
from models.decoder import WaveMambaSplitDecoder
from models.encoder import WaveMambaEncoder
from models.layers.bottleneck import BottleneckDecoder, BottleneckEncoder
from models.layers.channel import Channel
from models.layers.common import prepare_snr_tensor
from models.layers.snr_aware import build_snr_embedder


class WaveMamba(nn.Module):
    """WaveCC-JSCC 总模型。"""

    def __init__(self, config):
        super().__init__()
        self.config = config
        model_cfg = config['model']
        channel_cfg = config['channel']

        # 特征级的 SNR 自适应：作用在 encoder / bottleneck / decoder 内部。
        self.use_snr_feature_adapt = get_feature_snr_adapt(model_cfg)
        snr_embed_dim = model_cfg.get('snr_embed_dim', 64)

        # 动态功率分配相关开关。
        power_cfg = get_power_allocator_switches(config)
        self.use_adaptive_power = power_cfg['use_adaptive_power']
        self.use_snr_for_power = power_cfg['use_snr_for_power']
        self.use_content_for_power = power_cfg['use_content_for_power']

        # 只要特征调制或功率分配中至少有一项需要 SNR 信息，就构建共享 SNR embedder。
        self.need_snr_embedding = self.use_snr_feature_adapt or (
            self.use_adaptive_power and self.use_snr_for_power
        )

        bottleneck_hidden_ratio = float(model_cfg.get('bottleneck_hidden_ratio', 0.75))
        bottleneck_gate_reduction = int(model_cfg.get('bottleneck_gate_reduction', 4))
        bottleneck_base_ratio = float(model_cfg.get('bottleneck_base_ratio', 0.625))

        self.encoder = WaveMambaEncoder(config)
        self.decoder = WaveMambaSplitDecoder(config)
        self.channel = Channel(config)

        self.snr_embedder = build_snr_embedder(snr_embed_dim) if self.need_snr_embedding else None

        # 编码端 bottleneck：把特征映射到更适合传输的 latent。
        self.bottleneck_enc_ll = BottleneckEncoder(
            in_dim=self.encoder.ll_out_dim,
            out_dim=self.encoder.C_ll_out,
            use_snr_adapt=self.use_snr_feature_adapt,
            snr_embed_dim=snr_embed_dim,
            hidden_ratio=bottleneck_hidden_ratio,
            gate_reduction=bottleneck_gate_reduction,
            base_ratio=bottleneck_base_ratio,
        )
        self.bottleneck_enc_hh = BottleneckEncoder(
            in_dim=self.encoder.hh_out_dim,
            out_dim=self.encoder.C_hh_out,
            use_snr_adapt=self.use_snr_feature_adapt,
            snr_embed_dim=snr_embed_dim,
            hidden_ratio=bottleneck_hidden_ratio,
            gate_reduction=bottleneck_gate_reduction,
            base_ratio=bottleneck_base_ratio,
        )

        # 解码端 bottleneck：把信道输出的 latent 还原回解码器需要的特征维度。
        self.bottleneck_dec_ll = BottleneckDecoder(
            in_dim=self.encoder.C_ll_out,
            out_dim=self.decoder.ll_input_dim,
            use_snr_adapt=self.use_snr_feature_adapt,
            snr_embed_dim=snr_embed_dim,
            hidden_ratio=bottleneck_hidden_ratio,
            gate_reduction=bottleneck_gate_reduction,
            base_ratio=bottleneck_base_ratio,
        )
        self.bottleneck_dec_hh = BottleneckDecoder(
            in_dim=self.encoder.C_hh_out,
            out_dim=self.decoder.hh_input_dim,
            use_snr_adapt=self.use_snr_feature_adapt,
            snr_embed_dim=snr_embed_dim,
            hidden_ratio=bottleneck_hidden_ratio,
            gate_reduction=bottleneck_gate_reduction,
            base_ratio=bottleneck_base_ratio,
        )

        # 功率分配相关超参数。
        self.total_power = float(channel_cfg.get('total_power', 1.0))
        self.static_ll_ratio = float(channel_cfg.get('static_ll_ratio', 0.80))
        self.min_ll_ratio = float(channel_cfg.get('min_ll_ratio', 0.70))
        self.max_ll_ratio = float(channel_cfg.get('max_ll_ratio', 0.90))
        assert 0.0 < self.static_ll_ratio < 1.0
        assert 0.0 < self.min_ll_ratio < self.max_ll_ratio < 1.0

        total_split_c = self.encoder.C_ll_out + self.encoder.C_hh_out
        self.ll_frac = self.encoder.C_ll_out / total_split_c
        self.hh_frac = self.encoder.C_hh_out / total_split_c

        # 根据配置自动推断功率分配器输入维度。
        alloc_in_dim = 0
        if self.use_adaptive_power:
            if self.use_snr_for_power:
                alloc_in_dim += snr_embed_dim
            if self.use_content_for_power:
                alloc_in_dim += self.encoder.ll_out_dim + self.encoder.hh_out_dim

        if self.use_adaptive_power and alloc_in_dim > 0:
            self.power_allocator = nn.Sequential(
                nn.Linear(alloc_in_dim, 128),
                nn.GELU(),
                nn.Linear(128, 1),
                nn.Sigmoid(),
            )
            nn.init.zeros_(self.power_allocator[-2].weight)
            if self.power_allocator[-2].bias is not None:
                nn.init.zeros_(self.power_allocator[-2].bias)
        else:
            self.power_allocator = None

    def _prepare_snr(self, snr, batch_size, device) -> Tuple[torch.Tensor | None, torch.Tensor | None]:
        """把外部输入的 snr 统一整理成 tensor，并可选生成 snr embedding。"""
        if not self.need_snr_embedding:
            return None, None
        snr_tensor = prepare_snr_tensor(snr, batch_size=batch_size, device=device)
        snr_feat = self.snr_embedder(snr_tensor)
        return snr_tensor, snr_feat

    def _build_power_allocator_input(self, snr_feat, feat_ll, feat_hh):
        """按配置决定功率分配器看哪些信息。"""
        pieces = []
        if self.use_snr_for_power and snr_feat is not None:
            pieces.append(snr_feat)
        if self.use_content_for_power:
            ll_stat = F.adaptive_avg_pool2d(feat_ll.abs(), 1).flatten(1)
            hh_stat = F.adaptive_avg_pool2d(feat_hh.abs(), 1).flatten(1)
            pieces.extend([ll_stat, hh_stat])
        if not pieces:
            return None
        return torch.cat(pieces, dim=1)

    def _allocate_power(self, snr_feat, feat_ll, feat_hh):
        """给 LL / HH 两条发送支路分配发射功率。"""
        if self.power_allocator is not None:
            alloc_in = self._build_power_allocator_input(snr_feat, feat_ll, feat_hh)
            if alloc_in is not None:
                alpha_raw = self.power_allocator(alloc_in).view(-1, 1, 1, 1)
                ll_ratio = self.min_ll_ratio + (self.max_ll_ratio - self.min_ll_ratio) * alpha_raw
                hh_ratio = 1.0 - ll_ratio
            else:
                ll_ratio = self.static_ll_ratio
                hh_ratio = 1.0 - ll_ratio
        else:
            ll_ratio = self.static_ll_ratio
            hh_ratio = 1.0 - ll_ratio

        # 再考虑 LL / HH 各自 latent 占比，换算成真正施加到每支路上的 power factor。
        p_ll = self.total_power * ll_ratio / self.ll_frac
        p_hh = self.total_power * hh_ratio / self.hh_frac
        return p_ll, p_hh

    def get_rate_summary(self, input_shape: Tuple[int, int, int, int]) -> Dict[str, float]:
        """根据输入尺寸估算 latent 尺寸、CBR 和压缩率。

        说明：
        - real_ratio：所有实值 latent 元素 / 输入图像元素数
        - cbr：复信道使用数 / 输入图像元素数
          因为信道层按 IQ 成对打包，故等于 real_ratio / 2
        """
        _, in_ch, h, w = input_shape
        num_down = max(self.encoder.num_stages - 1, 0)
        latent_h = h // (2 ** (1 + num_down))
        latent_w = w // (2 ** (1 + num_down))

        latent_real = (self.encoder.C_ll_out + self.encoder.C_hh_out) * latent_h * latent_w
        source_real = in_ch * h * w
        real_ratio = float(latent_real) / float(source_real)
        cbr = float(latent_real // 2) / float(source_real)
        return {
            'input_h': h,
            'input_w': w,
            'latent_h': latent_h,
            'latent_w': latent_w,
            'latent_channels': self.encoder.C_ll_out + self.encoder.C_hh_out,
            'real_ratio': real_ratio,
            'cbr': cbr,
            'compression_ratio': 1.0 / cbr,
        }

    def forward(self, x, snr, return_latent=False):
        # 1. 准备 SNR tensor / embedding。
        snr_tensor, snr_feat = self._prepare_snr(snr, batch_size=x.size(0), device=x.device)

        # 2. 编码器抽取低频与高频特征。
        feat_ll, feat_hh = self.encoder(x, snr_feat if self.use_snr_feature_adapt else None)

        # 3. 进入 bottleneck，得到将被送入信道的 latent。
        z_ll = self.bottleneck_enc_ll(feat_ll, snr_feat if self.use_snr_feature_adapt else None)
        z_hh = self.bottleneck_enc_hh(feat_hh, snr_feat if self.use_snr_feature_adapt else None)

        # 4. 根据 SNR / 内容统计决定两条支路的功率。
        p_ll, p_hh = self._allocate_power(snr_feat, feat_ll, feat_hh)

        # 5. 通过物理信道。
        channel_snr = snr_tensor if snr_tensor is not None else snr
        z_hat_ll = self.channel(z_ll, channel_snr, power_factor=p_ll)
        z_hat_hh = self.channel(z_hh, channel_snr, power_factor=p_hh)

        # 6. 解码端 bottleneck 恢复成解码器特征维度。
        dec_ll = self.bottleneck_dec_ll(z_hat_ll, snr_feat if self.use_snr_feature_adapt else None)
        dec_hh = self.bottleneck_dec_hh(z_hat_hh, snr_feat if self.use_snr_feature_adapt else None)

        # 7. 最终解码重建图像。
        if self.training:
            x_rec, ll_pred, hh_pred, hh_fused = self.decoder(
                dec_ll,
                dec_hh,
                snr_feat=snr_feat if self.use_snr_feature_adapt else None,
                clamp_output=False,
            )
            if return_latent:
                return x_rec, ll_pred, hh_pred, hh_fused, z_ll.detach(), z_hh.detach()
            return x_rec, ll_pred, hh_pred, hh_fused

        x_rec, _, _, _ = self.decoder(
            dec_ll,
            dec_hh,
            snr_feat=snr_feat if self.use_snr_feature_adapt else None,
            clamp_output=True,
        )

        # 功率统计：LL 支路实际功率占比
        if not self.training and getattr(self, 'return_power_ratio', False):
            ll_ratio = (p_ll * self.ll_frac) / self.total_power
            if isinstance(ll_ratio, torch.Tensor):
                ll_ratio_val = ll_ratio.mean().item()
            else:
                ll_ratio_val = float(ll_ratio)

            if return_latent:
                return x_rec, ll_ratio_val, z_ll.detach(), z_hh.detach()
            return x_rec, ll_ratio_val

        if return_latent:
            return x_rec, z_ll.detach(), z_hh.detach()

        return x_rec


def build_model(config):
    return WaveMamba(config)