"""信道层：把实值 latent 按 IQ 成对打包成复基带信号，并通过 AWGN / Rayleigh 信道。"""

import math

import torch
import torch.nn as nn


class Channel(nn.Module):
    """复基带信道模块。

    支持：
    - awgn     : 复高斯白噪声信道
    - rayleigh : 平坦 Rayleigh 衰落 + ZF/MMSE 等化
    - none     : 不加噪，仅做直通（可用作无信道上限）
    """

    def __init__(self, config):
        super().__init__()
        if isinstance(config, dict):
            channel_cfg = config.get('channel', {})
        else:
            channel_cfg = getattr(config, 'channel', {})
        self.chan_type = channel_cfg.get('type', 'awgn')
        self.rayleigh_equalizer = channel_cfg.get('rayleigh_equalizer', 'mmse')

    def power_normalize(self, x, power_factor=1.0):
        """把每个样本归一化到目标发射功率。"""
        b = x.shape[0]
        pwr = torch.mean(x.reshape(b, -1) ** 2, dim=1, keepdim=True).view(b, 1, 1, 1)
        if not isinstance(power_factor, torch.Tensor):
            power_factor = torch.tensor(power_factor, device=x.device, dtype=x.dtype)
        power_factor = power_factor.to(device=x.device, dtype=x.dtype)
        if power_factor.numel() == 1:
            power_factor = power_factor.view(1, 1, 1, 1)
        return x * torch.sqrt(power_factor / (pwr + 1e-7))

    def _snr_to_noise_power(self, snr):
        """把 dB 形式的 SNR 转成线性域噪声功率。"""
        if not isinstance(snr, torch.Tensor):
            snr = torch.tensor(snr, dtype=torch.float32)
        snr = snr.to(dtype=torch.float32)
        noise_pwr = torch.pow(10.0, -snr / 10.0)
        return noise_pwr

    def complex_awgn(self, x_complex, snr):
        """复 AWGN 信道。"""
        noise_pwr = self._snr_to_noise_power(snr).to(device=x_complex.device)
        if noise_pwr.numel() == 1:
            std = torch.sqrt(noise_pwr / 2.0)
        else:
            std = torch.sqrt(noise_pwr / 2.0).view(-1, 1, 1, 1)
        n_real = torch.randn_like(x_complex.real) * std
        n_imag = torch.randn_like(x_complex.imag) * std
        return x_complex + torch.complex(n_real, n_imag)

    def complex_rayleigh(self, x_complex, snr):
        """平坦 Rayleigh 衰落信道。

        输出后立即做等化：
        - zf   : 零迫
        - mmse : 最小均方误差
        """
        std_h = math.sqrt(0.5)
        h_real = torch.randn_like(x_complex.real) * std_h
        h_imag = torch.randn_like(x_complex.imag) * std_h
        h = torch.complex(h_real, h_imag)

        noise_pwr = self._snr_to_noise_power(snr).to(device=x_complex.device)
        if noise_pwr.numel() == 1:
            std_n = torch.sqrt(noise_pwr / 2.0)
            noise_term = noise_pwr.view(1, 1, 1, 1)
        else:
            std_n = torch.sqrt(noise_pwr / 2.0).view(-1, 1, 1, 1)
            noise_term = noise_pwr.view(-1, 1, 1, 1)

        n_real = torch.randn_like(x_complex.real) * std_n
        n_imag = torch.randn_like(x_complex.imag) * std_n
        n = torch.complex(n_real, n_imag)

        y = h * x_complex + n
        h_abs2 = h.real.pow(2) + h.imag.pow(2)
        if self.rayleigh_equalizer == 'zf':
            denom = h_abs2 + 1e-9
        else:
            denom = h_abs2 + noise_term + 1e-9
        return y * torch.conj(h) / denom

    def forward(self, x, snr, power_factor=1.0):
        if self.chan_type == 'none':
            return x
        assert x.dim() == 4, f'Channel expects [B, C, H, W], got shape {tuple(x.shape)}'
        assert x.shape[1] % 2 == 0, f'Channel expects even number of channels for IQ pairing, got C={x.shape[1]}'

        # 1. 先做功率归一化。
        x_norm = self.power_normalize(x, power_factor)

        # 2. 把偶数/奇数通道视作 I/Q 两路，打包成复数信号。
        x_complex = torch.complex(x_norm[:, 0::2, :, :], x_norm[:, 1::2, :, :]) / math.sqrt(2.0)

        # 3. 通过指定的信道。
        if self.chan_type == 'awgn':
            y_complex = self.complex_awgn(x_complex, snr)
        elif self.chan_type == 'rayleigh':
            y_complex = self.complex_rayleigh(x_complex, snr)
        else:
            y_complex = x_complex

        # 4. 再把复信号拆回实值通道，供后续网络继续处理。
        out = torch.empty_like(x)
        out[:, 0::2, :, :] = y_complex.real * math.sqrt(2.0)
        out[:, 1::2, :, :] = y_complex.imag * math.sqrt(2.0)
        return out
