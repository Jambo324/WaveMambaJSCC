"""低频 LL 主干中的核心混合块。

这个文件主要实现三件事：
1. 把二维特征图改写成若干一维扫描序列，再交给 Mamba / fallback mixer 做长程建模；
2. 构造一个局部卷积分支（LocalStructureBranch）；
3. 提供一个 local / global / hybrid 三模式统一实现的 VMambaBlock，方便消融实验。

你后面做消融时最常改的地方就是这里：
- local-only  : branch_mode='local'
- global-only : branch_mode='global'
- hybrid      : branch_mode='hybrid'
"""

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.config_utils import normalize_branch_mode
from models.layers.common import ConvMLP, RMSNorm2d, SafeMambaFallback
from models.layers.snr_aware import SNRAdapter

try:
    # 如果环境里安装了官方/第三方 mamba_ssm，就优先使用真正的 Mamba。
    from mamba_ssm import Mamba as _MambaImpl
except Exception:
    # 否则退回到一个轻量可运行的 fallback mixer，保证代码至少能正常训练/测试。
    _MambaImpl = None


class SequenceMixer(nn.Module):
    """一维序列混合器包装层。

    输入输出形状：
        x: [B, L, C]

    参数含义：
        d_model: 序列的通道维度 C
        d_state, d_conv, expand: Mamba / fallback mixer 的内部超参数
    """

    def __init__(self, d_model: int, d_state: int = 16, d_conv: int = 4, expand: int = 2):
        super().__init__()
        mixer_cls = _MambaImpl if _MambaImpl is not None else SafeMambaFallback
        self.mixer = mixer_cls(d_model=d_model, d_state=d_state, d_conv=d_conv, expand=expand)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mixer(x)


class DirectionalAggregator(nn.Module):
    """把 4 个扫描方向的输出做轻量融合。

    这里不用很重的空间注意力，而是先做全局平均池化，再根据 pooled context
    生成每个方向的通道权重，最后做加权和。
    """

    def __init__(self, d_model: int, n_dirs: int = 4, reduction: int = 8):
        super().__init__()
        hidden = max(d_model // reduction, 16)
        self.n_dirs = int(n_dirs)
        self.net = nn.Sequential(
            nn.Linear(d_model, hidden),
            nn.GELU(),
            nn.Linear(hidden, d_model * self.n_dirs),
        )
        # 最后一层置零，意味着训练初期各方向权重接近平均，更稳定。
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, ys):
        """参数 ys 是一个长度为 4 的序列，每个元素形状为 [B, C, H, W]。"""
        stack = torch.stack(list(ys), dim=1)  # [B, D, C, H, W]
        summary = stack.mean(dim=(1, 3, 4))   # [B, C]，汇聚 4 个方向和空间维信息
        weights = self.net(summary).view(summary.size(0), self.n_dirs, summary.size(1))
        weights = torch.softmax(weights, dim=1).unsqueeze(-1).unsqueeze(-1)
        return (stack * weights).sum(dim=1)


class DirectionalSS2D(nn.Module):
    """二维特征图的方向扫描模块。

    支持三种 directional_mode：
        - '4way' : 四个方向各自一套 mixer
        - 'axis' : 水平两个方向共用一套，垂直两个方向共用一套
        - 'shared': 四个方向共用同一套 mixer

    支持可选 window_size：
        - <= 0：全局扫描整张特征图
        - > 0 ：先切窗，再对每个窗口做扫描
    """

    def __init__(
        self,
        d_model: int,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
        directional_mode: str = '4way',
        window_size: int = 0,
        aggr_reduction: int = 8,
    ):
        super().__init__()
        self.d_model = d_model
        self.window_size = int(window_size)

        # 把各种字符串别名统一掉，避免配置写法不一致。
        mode = str(directional_mode).lower()
        if mode in ('true', '4', '4way'):
            mode = '4way'
        elif mode in ('false', '1', 'shared', 'share'):
            mode = 'shared'
        elif mode in ('2', 'axis', '2way'):
            mode = 'axis'
        self.directional_mode = mode

        # 根据 mode 决定需要几套 mixer。
        if mode == '4way':
            self.mixers = nn.ModuleList([
                SequenceMixer(d_model, d_state=d_state, d_conv=d_conv, expand=expand)
                for _ in range(4)
            ])
        elif mode == 'axis':
            self.mixers = nn.ModuleList([
                SequenceMixer(d_model, d_state=d_state, d_conv=d_conv, expand=expand)
                for _ in range(2)
            ])
        else:
            self.mixers = nn.ModuleList([
                SequenceMixer(d_model, d_state=d_state, d_conv=d_conv, expand=expand)
            ])

        self.aggregator = DirectionalAggregator(d_model, n_dirs=4, reduction=aggr_reduction)

    def _select_mixer(self, idx: int):
        """按方向索引挑选对应的 mixer。"""
        if self.directional_mode == '4way':
            return self.mixers[idx]
        if self.directional_mode == 'axis':
            # 0/1 视作一组，2/3 视作一组。
            return self.mixers[0] if idx < 2 else self.mixers[1]
        return self.mixers[0]

    def _scan_core(self, x: torch.Tensor) -> torch.Tensor:
        """真正执行扫描建模的核心逻辑。"""
        b, c, h, w = x.shape
        l = h * w

        # 四种扫描顺序：
        # x1: 按行正向
        # x2: 按行反向
        # x3: 按列正向
        # x4: 按列反向
        x1 = x.reshape(b, c, l).transpose(1, 2)                                # [B, L, C]
        x2 = torch.flip(x1, dims=[1])
        x3 = x.transpose(2, 3).contiguous().reshape(b, c, l).transpose(1, 2)
        x4 = torch.flip(x3, dims=[1])

        seqs = [x1, x2, x3, x4]
        outs = []
        for idx, seq in enumerate(seqs):
            outs.append(self._select_mixer(idx)(seq))

        # 把序列再还原回二维特征图。
        y1 = outs[0].transpose(1, 2).reshape(b, c, h, w)
        y2 = torch.flip(outs[1], dims=[1]).transpose(1, 2).reshape(b, c, h, w)
        y3 = outs[2].transpose(1, 2).reshape(b, c, w, h).transpose(2, 3).contiguous()
        y4 = torch.flip(outs[3], dims=[1]).transpose(1, 2).reshape(b, c, w, h).transpose(2, 3).contiguous()
        return self.aggregator((y1, y2, y3, y4))

    def _partition_windows(self, x: torch.Tensor):
        """把特征图切成多个窗口，便于局部 windowed selective scan。"""
        b, c, h, w = x.shape
        ws = self.window_size
        pad_h = (ws - h % ws) % ws
        pad_w = (ws - w % ws) % ws
        if pad_h > 0 or pad_w > 0:
            # 反射填充通常比零填充更自然。
            x = F.pad(x, (0, pad_w, 0, pad_h), mode='reflect')
        hp, wp = x.shape[-2:]
        x = x.view(b, c, hp // ws, ws, wp // ws, ws)
        x = x.permute(0, 2, 4, 1, 3, 5).contiguous().view(-1, c, ws, ws)
        return x, (b, hp, wp, pad_h, pad_w)

    def _reverse_windows(self, windows: torch.Tensor, meta):
        """把切窗结果重新拼回原始特征图。"""
        b, hp, wp, pad_h, pad_w = meta
        ws = self.window_size
        c = windows.shape[1]
        x = windows.view(b, hp // ws, wp // ws, c, ws, ws)
        x = x.permute(0, 3, 1, 4, 2, 5).contiguous().view(b, c, hp, wp)
        if pad_h > 0 or pad_w > 0:
            x = x[..., : hp - pad_h, : wp - pad_w]
        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.window_size <= 0 or min(x.shape[-2:]) <= self.window_size:
            return self._scan_core(x)

        windows, meta = self._partition_windows(x)
        out = self._scan_core(windows)
        return self._reverse_windows(out, meta)


class LocalStructureBranch(nn.Module):
    """局部分支：用深度可分离卷积捕获边缘、纹理和邻域结构。"""

    def __init__(self, dim: int, kernel_size: int = 5):
        super().__init__()
        pad = kernel_size // 2
        self.branch = nn.Sequential(
            nn.Conv2d(dim, dim, kernel_size=kernel_size, padding=pad, groups=dim, bias=True),
            nn.GELU(),
            nn.Conv2d(dim, dim, kernel_size=3, padding=2, dilation=2, groups=dim, bias=True),
            nn.GELU(),
            nn.Conv2d(dim, dim, kernel_size=1, bias=True),
        )
        # 末层置零，初始时接近 identity residual。
        nn.init.zeros_(self.branch[-1].weight)
        if self.branch[-1].bias is not None:
            nn.init.zeros_(self.branch[-1].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.branch(x)


class BranchGate(nn.Module):
    """多分支门控器。

    给定若干个分支特征，先做通道统计，再生成每个分支的权重。
    这里主要用于 hybrid 模式下的 local/global 融合。
    """

    def __init__(self, dim: int, n_branches: int = 2, reduction: int = 8):
        super().__init__()
        hidden = max((dim * n_branches) // reduction, 16)
        self.n_branches = n_branches
        self.dim = dim
        self.net = nn.Sequential(
            nn.Linear(dim * n_branches, hidden),
            nn.GELU(),
            nn.Linear(hidden, dim * n_branches),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, feats, bias: Optional[torch.Tensor] = None):
        pooled = torch.cat([f.mean(dim=(2, 3)) for f in feats], dim=1)
        gates = self.net(pooled)
        if bias is not None:
            gates = gates + bias
        gates = gates.view(pooled.size(0), self.n_branches, self.dim)
        gates = torch.sigmoid(gates).unsqueeze(-1).unsqueeze(-1)
        return gates


class VMambaBlock(nn.Module):
    """低频 LL 主干块。

    支持三种分支模式：
        - local  : 只走局部卷积分支
        - global : 只走全局扫描分支
        - hybrid : 两个分支都走，并用门控融合

    接口：
        输入：x [B, C, H, W]，snr_feat [B, D] 或 None
        输出：与输入同形状的特征图 [B, C, H, W]
    """

    def __init__(
        self,
        dim: int,
        use_snr_adapt: bool = False,
        snr_embed_dim: int = 64,
        window_size: int = 0,
        local_kernel_size: int = 5,
        directional_mode: str = '4way',
        mlp_ratio: float = 2.0,
        branch_mode: str = 'hybrid',
        branch_gate_reduction: int = 8,
        aggr_reduction: int = 8,
    ):
        super().__init__()
        self.use_snr_adapt = use_snr_adapt
        self.branch_mode = normalize_branch_mode(branch_mode)
        self.use_local = self.branch_mode in {'local', 'hybrid'}
        self.use_global = self.branch_mode in {'global', 'hybrid'}

        # 第一层归一化后，进入 local/global 主体分支。
        self.norm1 = RMSNorm2d(dim)
        # 第二层归一化后，进入 FFN 残差分支。
        self.norm2 = RMSNorm2d(dim)

        self.local_branch = LocalStructureBranch(dim, kernel_size=local_kernel_size) if self.use_local else None
        self.global_branch = None
        self.branch_gate = None
        if self.use_global:
            self.global_branch = DirectionalSS2D(
                d_model=dim,
                directional_mode=directional_mode,
                window_size=window_size,
                aggr_reduction=aggr_reduction,
            )
        if self.branch_mode == 'hybrid':
            self.branch_gate = BranchGate(dim, n_branches=2, reduction=branch_gate_reduction)

        hidden_dim = max(int(dim * mlp_ratio), dim)
        self.ffn = ConvMLP(dim, hidden_dim=hidden_dim, zero_init_last=True)

        if use_snr_adapt:
            self.pre_adapter = SNRAdapter(dim, snr_embed_dim, mode='film')
            self.post_adapter = SNRAdapter(dim, snr_embed_dim, mode='film')
            self.branch_gate_bias = nn.Linear(snr_embed_dim, dim * 2) if self.branch_mode == 'hybrid' else None
            if self.branch_gate_bias is not None:
                nn.init.zeros_(self.branch_gate_bias.weight)
                nn.init.zeros_(self.branch_gate_bias.bias)
        else:
            self.pre_adapter = None
            self.post_adapter = None
            self.branch_gate_bias = None

    def forward(self, x: torch.Tensor, snr_feat: Optional[torch.Tensor] = None) -> torch.Tensor:
        # 先做归一化，再按需要做 SNR 条件调制。
        h = self.norm1(x)
        if self.pre_adapter is not None and snr_feat is not None:
            h = self.pre_adapter(h, snr_feat)

        if self.branch_mode == 'local':
            # local-only：最适合做 M1 消融。
            x = x + self.local_branch(h)
        elif self.branch_mode == 'global':
            # global-only：最适合做 M2 消融。
            x = x + self.global_branch(h)
        else:
            # hybrid：同时计算 local/global，再用门控自适应融合。
            local_feat = self.local_branch(h)
            global_feat = self.global_branch(h)
            bias = None
            if self.branch_gate_bias is not None and snr_feat is not None:
                bias = self.branch_gate_bias(snr_feat)
            gates = self.branch_gate((local_feat, global_feat), bias=bias)
            x = x + gates[:, 0] * local_feat + gates[:, 1] * global_feat

        # 第二个残差子层：轻量 ConvMLP。
        h2 = self.norm2(x)
        if self.post_adapter is not None and snr_feat is not None:
            h2 = self.post_adapter(h2, snr_feat)
        x = x + self.ffn(h2)
        return x
