"""一些在多个模块中都会复用的基础层和工具函数。"""

import torch
import torch.nn as nn
from typing import Optional


class LayerNorm2d(nn.Module):
    """适用于图像张量 [B, C, H, W] 的 LayerNorm。

    与常规 LayerNorm 不同，这里是沿着通道维做归一化，
    这样更适合卷积特征图。
    """

    def __init__(self, num_channels: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(num_channels))
        self.bias = nn.Parameter(torch.zeros(num_channels))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 计算每个像素位置在通道维上的均值和方差。
        u = x.mean(1, keepdim=True)
        s = (x - u).pow(2).mean(1, keepdim=True)
        x = (x - u) / torch.sqrt(s + self.eps)
        x = self.weight[:, None, None] * x + self.bias[:, None, None]
        return x


class RMSNorm2d(nn.Module):
    """图像版 RMSNorm，只使用均方根进行归一化。"""

    def __init__(self, num_channels: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(num_channels))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = x.pow(2).mean(1, keepdim=True).add(self.eps).sqrt()
        return (x / rms) * self.weight[:, None, None]


class DropPath(nn.Module):
    """Stochastic Depth。

    训练时随机丢弃整条残差路径；测试时恒等映射。
    """

    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        self.drop_prob = float(drop_prob)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep_prob = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
        random_tensor.floor_()
        return x.div(keep_prob) * random_tensor


class ZeroInitConv2d(nn.Conv2d):
    """权重和偏置都置零的 Conv2d，适合做稳定的 residual head。"""

    def reset_parameters(self) -> None:
        super().reset_parameters()
        nn.init.zeros_(self.weight)
        if self.bias is not None:
            nn.init.zeros_(self.bias)


def zero_module(module: nn.Module) -> nn.Module:
    """把某个模块的全部参数置零。"""
    for p in module.parameters():
        nn.init.zeros_(p)
    return module


def prepare_snr_tensor(snr, batch_size: int, device: torch.device) -> torch.Tensor:
    """把外部输入的 snr 统一整理成 [B, 1] 的 float tensor。"""
    if not isinstance(snr, torch.Tensor):
        snr_tensor = torch.tensor(snr, device=device, dtype=torch.float32)
    else:
        snr_tensor = snr.to(device=device, dtype=torch.float32)

    if snr_tensor.numel() == 1:
        snr_tensor = snr_tensor.view(1, 1).expand(batch_size, 1)
    else:
        snr_tensor = snr_tensor.view(batch_size, 1)
    return snr_tensor


def mod_crop_tensor(x: torch.Tensor, multiple: int = 8) -> torch.Tensor:
    """把张量裁到 multiple 的整数倍，便于 DWT / 多次下采样。"""
    h, w = x.shape[-2:]
    h_new = h - (h % multiple)
    w_new = w - (w % multiple)
    if h_new == h and w_new == w:
        return x
    return x[..., :h_new, :w_new]


class ConvMLP(nn.Module):
    """卷积版 MLP。

    结构：
        1x1 升维 -> 深度卷积混合空间 -> 1x1 降维
    """

    def __init__(self, dim: int, hidden_dim: Optional[int] = None, zero_init_last: bool = True):
        super().__init__()
        hidden_dim = hidden_dim or dim * 4
        self.net = nn.Sequential(
            nn.Conv2d(dim, hidden_dim, kernel_size=1, bias=True),
            nn.GELU(),
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, padding=1, groups=hidden_dim, bias=True),
            nn.GELU(),
            nn.Conv2d(hidden_dim, dim, kernel_size=1, bias=True),
        )
        if zero_init_last:
            nn.init.zeros_(self.net[-1].weight)
            if self.net[-1].bias is not None:
                nn.init.zeros_(self.net[-1].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ResidualProjector(nn.Module):
    """零初始化的 1x1 残差投影层。

    这种设计常用于“先从 identity 开始学习”，让训练更稳。
    """

    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.proj = nn.Conv2d(in_dim, out_dim, kernel_size=1, bias=True)
        nn.init.zeros_(self.proj.weight)
        if self.proj.bias is not None:
            nn.init.zeros_(self.proj.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x)


class ChannelGate(nn.Module):
    """轻量通道注意力。"""

    def __init__(self, channels: int, reduction: int = 4):
        super().__init__()
        hidden = max(channels // reduction, 8)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.net = nn.Sequential(
            nn.Conv2d(channels, hidden, kernel_size=1, bias=True),
            nn.GELU(),
            nn.Conv2d(hidden, channels, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.net(self.pool(x))


class SafeMambaFallback(nn.Module):
    """当环境里没有 mamba_ssm 时使用的安全替代 mixer。

    这不是严格等价于 Mamba，只是为了保证代码在普通环境里也能运行。
    """

    def __init__(self, d_model: int, d_state: int = 16, d_conv: int = 4, expand: int = 2):
        super().__init__()
        hidden = max(d_model * expand, d_model)
        kernel = max(int(d_conv), 3)
        if kernel % 2 == 0:
            kernel += 1
        self.in_proj = nn.Linear(d_model, hidden)
        self.act = nn.GELU()
        self.dwconv = nn.Conv1d(hidden, hidden, kernel_size=kernel, padding=kernel // 2, groups=hidden, bias=True)
        self.out_proj = nn.Linear(hidden, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.in_proj(x)
        y = self.act(y)
        y = self.dwconv(y.transpose(1, 2)).transpose(1, 2)
        y = self.act(y)
        return self.out_proj(y)
