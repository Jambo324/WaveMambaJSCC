"""查看模型参数量、FLOPs 和 CBR 的辅助脚本。"""

import argparse
import sys
from pathlib import Path

import torch
import yaml


def parse_args():
    parser = argparse.ArgumentParser(description="WaveCC-JSCC Params / FLOPs / CBR")
    parser.add_argument(
        "--exp_dir",
        type=str,
        default="checkpoints/Wave_CC/JNU/AWGN/Full-V2_MSE_FeatAdapt_PowerSNRContent_RandSNR_C24",
        help="实验目录（内部应包含 config.yaml）",
    )
    parser.add_argument("--config", type=str, default=None, help="直接指定配置文件路径")
    parser.add_argument("--height", type=int, default=256, help="输入图像高度")
    parser.add_argument("--width", type=int, default=256, help="输入图像宽度")
    parser.add_argument("--batch_size", type=int, default=1, help="统计 FLOPs 时使用的 batch size")
    parser.add_argument("--snr", type=float, default=10.0, help="推理时假设的 SNR")
    parser.add_argument("--device", type=str, default="cuda", choices=["cuda", "cpu"])
    return parser.parse_args()


def resolve_config_path(args):
    if args.exp_dir is not None:
        config_path = Path(args.exp_dir) / "config.yaml"
        assert config_path.exists(), f"找不到 config.yaml: {config_path}"
        return str(config_path)
    assert args.config is not None, "必须提供 --exp_dir 或 --config"
    return args.config


def load_config(config_path):
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def setup_import_root(config_path):
    cfg_path = Path(config_path).resolve()
    project_root = cfg_path.parent.parent if cfg_path.parent.name == "configs" else cfg_path.parent
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))
    return project_root


def count_parameters(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def format_num(x):
    if x >= 1e9:
        return f"{x/1e9:.2f}B"
    if x >= 1e6:
        return f"{x/1e6:.2f}M"
    if x >= 1e3:
        return f"{x/1e3:.2f}K"
    return str(x)


class Wrapper(torch.nn.Module):
    """把 (x, snr) 形式的模型包装成只接收 x，便于 THOP 统计。"""

    def __init__(self, model, snr):
        super().__init__()
        self.model = model
        self.snr = snr

    def forward(self, x):
        out = self.model(x, self.snr)
        if isinstance(out, tuple):
            return out[0]
        return out


def count_flops(model, dummy):
    try:
        from thop import profile
    except Exception:
        return None

    with torch.no_grad():
        flops, _ = profile(model, inputs=(dummy,), verbose=False)
    return flops


def main():
    args = parse_args()
    config_path = resolve_config_path(args)
    config = load_config(config_path)
    setup_import_root(config_path)

    from models.wave_mamba import WaveMamba

    device = torch.device("cuda:0" if args.device == "cuda" and torch.cuda.is_available() else "cpu")
    config["device_obj"] = device

    model = WaveMamba(config).to(device).eval()
    total, trainable = count_parameters(model)

    dummy = torch.randn(args.batch_size, 3, args.height, args.width).to(device)
    wrapped = Wrapper(model, args.snr).to(device)
    flops = count_flops(wrapped, dummy)
    rate_info = model.get_rate_summary((args.batch_size, 3, args.height, args.width))

    print("=" * 68)
    print("Model Stats (来自训练配置)")
    print("=" * 68)
    print(f"Config Path     : {config_path}")
    print(f"Input           : {args.height}x{args.width}")
    print(f"SNR             : {args.snr}")
    print("-" * 68)
    print(f"Params          : {format_num(total)} ({total})")
    print(f"Trainable       : {format_num(trainable)}")
    if flops is not None:
        print(f"FLOPs           : {format_num(flops)} ({flops:.0f})")
    else:
        print("FLOPs           : 需要先 pip install thop")
    print("-" * 68)
    print(f"Latent Shape    : {rate_info['latent_channels']} x {rate_info['latent_h']} x {rate_info['latent_w']}")
    print(f"Real Ratio      : {rate_info['real_ratio']:.6f}")
    print(f"CBR             : {rate_info['cbr']:.6f}")
    print(f"Compression     : {rate_info['compression_ratio']:.2f}x")
    print("=" * 68)


if __name__ == "__main__":
    main()
