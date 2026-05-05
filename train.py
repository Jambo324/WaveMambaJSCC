"""训练脚本（带详细中文注释版）。

本脚本负责：
1. 读取配置文件；
2. 构建数据集 / DataLoader；
3. 初始化模型、优化器、学习率调度器、AMP；
4. 执行训练与验证；
5. 保存 checkpoint；
6. 输出更适合论文实验记录的日志（包含 CBR）。

注意：
- 这里尽量不改变原始训练逻辑和数据流，只做结构整理、注释增强和日志优化；
- 频域辅助监督仍然保持原有做法：最终图像 MSE + LL/HH 辅助损失；
- 你做消融实验时，优先改 YAML，不需要频繁改 Python 源码。
"""

from __future__ import annotations

import argparse
import logging
import os
import random
import shutil
import time
from contextlib import nullcontext
from datetime import datetime
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import yaml
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from models.config_utils import describe_ablation, get_feature_snr_adapt
from models.layers.common import mod_crop_tensor
from models.layers.dwt import DWTForward
from models.wave_mamba import WaveMamba

try:
    # 提高 matmul 精度设置（新版本 PyTorch 才有）。
    torch.set_float32_matmul_precision('high')
except Exception:
    pass


def get_config():
    """读取 YAML 配置，并补充 device 等运行时字段。"""
    parser = argparse.ArgumentParser(description='WaveCC-JSCC Training')
    parser.add_argument('--config', default='configs/config.yaml', help='YAML 配置文件路径')
    parser.add_argument('--resume', default=None, help='覆盖 YAML 中的 resume 路径')
    args = parser.parse_args()

    with open(args.config, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)

    if args.resume:
        config['train']['resume'] = args.resume

    # 这里通过 CUDA_VISIBLE_DEVICES 指定可见 GPU，再统一把模型放到 cuda:0。
    gpu_id = str(config['device'].get('gpu_id', '0'))
    os.environ['CUDA_VISIBLE_DEVICES'] = gpu_id
    config['device_obj'] = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    config['experiment']['config_path'] = args.config
    return config


def set_seed(seed: int):
    """固定随机种子，保证实验可复现。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


class AverageMeter:
    """记录某个标量指标当前值、累积平均值等。"""

    def __init__(self, name, fmt=':f'):
        self.name = name
        self.fmt = fmt
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / max(self.count, 1)

    def __str__(self):
        fmtstr = '{name} {val' + self.fmt + '} ({avg' + self.fmt + '})'
        return fmtstr.format(**self.__dict__)


def psnr(img1, img2):
    """计算 PSNR。输入默认位于 [0, 1]。"""
    mse = torch.mean((img1 - img2) ** 2)
    if mse == 0:
        return torch.tensor(100.0, device=img1.device)
    return 10 * torch.log10(torch.tensor(1.0, device=img1.device) / mse)


def flatten_hh_target(hh_gt):
    """把 DWT 输出的高频标签统一展平成 [B, 3C, H, W]。"""
    if hh_gt.dim() == 4:
        return hh_gt
    if hh_gt.dim() == 5:
        b, c, d, h, w = hh_gt.shape
        assert d == 3, f'Expected high-frequency orientation dim=3, got {d}'
        return hh_gt.contiguous().view(b, c * d, h, w)
    raise ValueError(f'Unsupported hh_gt shape: {tuple(hh_gt.shape)}')


class DummyGradScaler:
    """当 AMP 不可用时，模拟一个同接口的 scaler，避免代码分叉。"""

    def __init__(self, enabled=False):
        self._enabled = bool(enabled)

    def scale(self, loss):
        return loss

    def unscale_(self, optimizer):
        return None

    def step(self, optimizer):
        optimizer.step()

    def update(self):
        return None

    def is_enabled(self):
        return False

    def state_dict(self):
        return {}

    def load_state_dict(self, state_dict):
        return None


def make_grad_scaler(device, enabled):
    """兼容不同 PyTorch 版本的 GradScaler 构造方式。"""
    enabled = bool(enabled) and device.type == 'cuda'
    if not enabled:
        return DummyGradScaler(enabled=False)

    amp_mod = getattr(torch, 'amp', None)
    if amp_mod is not None and hasattr(amp_mod, 'GradScaler'):
        try:
            return amp_mod.GradScaler(device.type, enabled=True)
        except TypeError:
            try:
                return amp_mod.GradScaler(enabled=True)
            except TypeError:
                pass

    cuda_amp = getattr(getattr(torch, 'cuda', None), 'amp', None)
    if cuda_amp is not None and hasattr(cuda_amp, 'GradScaler'):
        return cuda_amp.GradScaler(enabled=True)

    return DummyGradScaler(enabled=False)


def get_autocast_context(device, enabled):
    """兼容不同 PyTorch 版本的 autocast。"""
    enabled = bool(enabled) and device.type == 'cuda'
    if not enabled:
        return nullcontext()

    amp_mod = getattr(torch, 'amp', None)
    if amp_mod is not None and hasattr(amp_mod, 'autocast'):
        try:
            return amp_mod.autocast(device_type=device.type, enabled=True)
        except TypeError:
            try:
                return amp_mod.autocast(device.type, enabled=True)
            except TypeError:
                pass

    if hasattr(torch, 'autocast'):
        try:
            return torch.autocast(device_type=device.type, enabled=True)
        except TypeError:
            try:
                return torch.autocast(device.type, enabled=True)
            except TypeError:
                pass

    cuda_amp = getattr(getattr(torch, 'cuda', None), 'amp', None)
    if cuda_amp is not None and hasattr(cuda_amp, 'autocast'):
        return cuda_amp.autocast(enabled=True)

    return nullcontext()


def save_checkpoint(state, is_best, dir_path, filename='checkpoint.pth'):
    """保存当前 checkpoint，同时额外维护 last.pth / model_best.pth。"""
    os.makedirs(dir_path, exist_ok=True)
    path = os.path.join(dir_path, filename)
    torch.save(state, path)

    last_path = os.path.join(dir_path, 'last.pth')
    shutil.copyfile(path, last_path)

    if is_best:
        shutil.copyfile(path, os.path.join(dir_path, 'model_best.pth'))


def get_logger(log_dir):
    """同时输出到终端和日志文件。"""
    os.makedirs(log_dir, exist_ok=True)
    log_file = os.path.join(log_dir, f"train_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")
    logger = logging.getLogger('train')
    logger.setLevel(logging.INFO)
    logger.propagate = False
    if logger.handlers:
        logger.handlers.clear()

    fh = logging.FileHandler(log_file)
    fh.setFormatter(logging.Formatter('%(asctime)s - %(message)s'))
    logger.addHandler(fh)

    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)
    ch.setFormatter(logging.Formatter('%(message)s'))
    logger.addHandler(ch)
    return logger


def pil_to_tensor(img: Image.Image) -> torch.Tensor:
    """把 PIL 图片转成 [C, H, W] 的 float tensor，范围 [0, 1]。"""
    arr = np.array(img, dtype=np.float32) / 255.0
    if arr.ndim == 2:
        arr = np.expand_dims(arr, axis=-1)
    return torch.from_numpy(arr).permute(2, 0, 1).contiguous()


class DIV2KDataset(Dataset):
    """训练/验证共用的简单图像数据集。

    参数：
        root_dir : 图像目录
        crop_size: 训练时随机裁剪尺寸
        is_train : True 时执行随机裁剪和翻转；False 时只读取整图
    """

    def __init__(self, root_dir, crop_size=256, is_train=True):
        super().__init__()
        self.image_paths = []
        self.crop_size = int(crop_size)
        self.is_train = bool(is_train)
        if not os.path.exists(root_dir):
            raise FileNotFoundError(f'Dataset path not found: {root_dir}')

        for root, _, files in os.walk(root_dir):
            for file in files:
                if file.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp')):
                    self.image_paths.append(os.path.join(root, file))
        self.image_paths.sort()
        if len(self.image_paths) == 0:
            raise RuntimeError(f'No valid images found under: {root_dir}')

    def __len__(self):
        return len(self.image_paths)

    def _random_crop(self, img: Image.Image) -> Image.Image:
        """训练时随机裁剪。"""
        w, h = img.size
        th = min(self.crop_size, h)
        tw = min(self.crop_size, w)
        if h == th and w == tw:
            return img
        top = random.randint(0, h - th)
        left = random.randint(0, w - tw)
        return img.crop((left, top, left + tw, top + th))

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        try:
            img = Image.open(img_path).convert('RGB')
            if self.is_train:
                img = self._random_crop(img)
                if random.random() < 0.5:
                    img = img.transpose(Image.FLIP_LEFT_RIGHT)
            else:
                w, h = img.size
                th = min(self.crop_size, h)
                tw = min(self.crop_size, w)
                left = (w - tw) // 2
                top = (h - th) // 2
                img = img.crop((left, top, left + tw, top + th))
            return pil_to_tensor(img)
        except Exception as exc:
            raise RuntimeError(f'Failed to load image: {img_path}') from exc


def get_loss_weights(config, epoch):
    """根据 warmup 策略获取本 epoch 的损失权重。"""
    weights_cfg = config['train'].get('loss_weights', {})
    lambda_ll = float(weights_cfg.get('lambda_ll', 0.0))
    lambda_hh = float(weights_cfg.get('lambda_hh', 0.0))
    lambda_hh_fused = float(weights_cfg.get('lambda_hh_fused', 0.0))

    warmup_epochs = int(config['train'].get('hh_loss_warmup_epochs', 20))
    if warmup_epochs > 0:
        ramp = min(1.0, float(epoch + 1) / float(warmup_epochs))
    else:
        ramp = 1.0
    return lambda_ll, lambda_hh * ramp, lambda_hh_fused * ramp


def unwrap_model_output(output_tuple):
    """兼容训练态模型返回 tuple，验证态返回单张图像的写法。"""
    if isinstance(output_tuple, tuple):
        x_rec = output_tuple[0]
        ll_pred = output_tuple[1] if len(output_tuple) > 1 else None
        hh_pred = output_tuple[2] if len(output_tuple) > 2 else None
        hh_fused = output_tuple[3] if len(output_tuple) > 3 else None
        return x_rec, ll_pred, hh_pred, hh_fused, True
    return output_tuple, None, None, None, False


def compute_joint_loss(
    images,
    x_rec,
    ll_pred,
    hh_pred,
    hh_fused,
    criterion,
    dwt_loss_func,
    mse_loss,
    l1_loss,
    lambda_ll,
    lambda_hh,
    lambda_hh_fused,
):
    """计算主重建损失 + 联合频域辅助监督。"""
    loss = criterion(x_rec, images)
    l_ll_val = 0.0
    l_hh_val = 0.0
    l_hh_fused_val = 0.0

    use_joint_loss = (lambda_ll > 0 or lambda_hh > 0 or lambda_hh_fused > 0) and (ll_pred is not None or hh_pred is not None or hh_fused is not None)
    if not use_joint_loss:
        return loss, l_ll_val, l_hh_val, l_hh_fused_val

    with torch.no_grad():
        ll_gt, hh_gt_list = dwt_loss_func(images)
        hh_gt = flatten_hh_target(hh_gt_list[0])

    if lambda_ll > 0 and ll_pred is not None:
        loss_ll = mse_loss(ll_pred, ll_gt)
        loss = loss + lambda_ll * loss_ll
        l_ll_val = loss_ll.item()

    if lambda_hh > 0 and hh_pred is not None:
        loss_hh = l1_loss(hh_pred, hh_gt)
        loss = loss + lambda_hh * loss_hh
        l_hh_val = loss_hh.item()

    if lambda_hh_fused > 0 and hh_fused is not None:
        loss_hh_fused = l1_loss(hh_fused, hh_gt)
        loss = loss + lambda_hh_fused * loss_hh_fused
        l_hh_fused_val = loss_hh_fused.item()

    return loss, l_ll_val, l_hh_val, l_hh_fused_val


def build_experiment_name(config: Dict) -> str:
    """根据配置自动生成实验名，便于后续看 checkpoint 目录。"""
    model_cfg = config['model']
    train_cfg = config['train']
    channel_cfg = config['channel']

    w_cfg = train_cfg.get('loss_weights', {})
    w_ll = float(w_cfg.get('lambda_ll', 0.0))
    w_hh = float(w_cfg.get('lambda_hh', 0.0))
    w_hh_fused = float(w_cfg.get('lambda_hh_fused', 0.0))
    loss_tag = 'Joint' if (w_ll > 0 or w_hh > 0 or w_hh_fused > 0) else 'MSE'

    feature_adapt = get_feature_snr_adapt(model_cfg)
    adapt_tag = 'FeatAdapt' if feature_adapt else 'FeatBase'

    if channel_cfg.get('use_adaptive_power', feature_adapt):
        if channel_cfg.get('power_allocator_use_snr', True) and channel_cfg.get('power_allocator_use_content', True):
            power_tag = 'PowerSNRContent'
        elif channel_cfg.get('power_allocator_use_snr', True):
            power_tag = 'PowerSNR'
        elif channel_cfg.get('power_allocator_use_content', True):
            power_tag = 'PowerContent'
        else:
            power_tag = 'PowerAdaptive'
    else:
        power_tag = 'PowerStatic'

    snr_list = channel_cfg.get('train_snrs', [])
    snr_mode = 'RandSNR' if len(snr_list) > 1 else f"Fix{int(channel_cfg.get('snr', 10))}"

    base_name = config['experiment'].get('name', 'WaveCCJSCC')
    return f"{base_name}_{loss_tag}_{adapt_tag}_{power_tag}_{snr_mode}_C{model_cfg['C']}"


def build_dataloaders(config: Dict):
    """构建训练集和验证集 DataLoader。"""
    train_ds = DIV2KDataset(config['data']['train_dir'], crop_size=config['data']['crop_size'], is_train=True)
    val_ds = DIV2KDataset(config['data']['val_dir'], crop_size=config['data']['crop_size'], is_train=False)

    num_workers = int(config['data']['workers'])
    loader_kwargs = dict(num_workers=num_workers, pin_memory=torch.cuda.is_available())
    if num_workers > 0:
        loader_kwargs['persistent_workers'] = True

    train_loader = DataLoader(
        train_ds,
        batch_size=config['data']['batch_size'],
        shuffle=True,
        **loader_kwargs,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=1,
        shuffle=False,
        **loader_kwargs,
    )
    return train_loader, val_loader


def format_rate_summary(rate_info: Dict[str, float]) -> str:
    """把 rate / CBR 信息整理成方便打印的一行字符串。"""
    return (
        f"Input={rate_info['input_h']}x{rate_info['input_w']} | "
        f"Latent={rate_info['latent_channels']}x{rate_info['latent_h']}x{rate_info['latent_w']} | "
        f"CBR={rate_info['cbr']:.6f} | "
        f"RealRatio={rate_info['real_ratio']:.6f} | "
        f"Compression={rate_info['compression_ratio']:.2f}x"
    )


def log_run_summary(logger, config, model):
    """启动训练前打印最重要的实验摘要。"""
    model_cfg = config['model']
    train_cfg = config['train']
    data_cfg = config['data']

    weights_cfg = train_cfg.get('loss_weights', {})
    w_ll = float(weights_cfg.get('lambda_ll', 0.0))
    w_hh = float(weights_cfg.get('lambda_hh', 0.0))
    w_hh_fused = float(weights_cfg.get('lambda_hh_fused', 0.0))

    logger.info('=' * 88)
    logger.info(f"Device              : {config['device_obj']}")
    logger.info(f"Train SNRs          : {config['channel'].get('train_snrs', 'N/A')}")
    logger.info(f"Val/Test SNRs       : {config['channel'].get('test_snrs', 'N/A')}")
    logger.info(f"Feature SNR Adapt   : {get_feature_snr_adapt(model_cfg)}")
    logger.info(f"Ablation Switches   : {describe_ablation(config)}")
    logger.info(f"Loss Weights        : LL={w_ll}, HH={w_hh}, HH_FUSED={w_hh_fused}")
    logger.info(
        f"Train Crop / Batch  : {data_cfg['crop_size']} / {data_cfg['batch_size']} | "
        f"Val Mod Crop        : {data_cfg.get('val_mod_crop', 8)}"
    )
    rate_info = model.get_rate_summary((1, 3, int(data_cfg['crop_size']), int(data_cfg['crop_size'])))
    logger.info(f"Rate Summary        : {format_rate_summary(rate_info)}")
    logger.info('=' * 88)


def train_one_epoch(train_loader, model, criterion, optimizer, scaler, epoch, config, logger, rate_info):
    """执行一个 epoch 的训练。"""
    losses = AverageMeter('Loss', ':.4f')
    losses_ll = AverageMeter('L_LL', ':.4f')
    losses_hh = AverageMeter('L_HH', ':.4f')
    losses_hh_fused = AverageMeter('L_HH_F', ':.4f')
    psnrs = AverageMeter('PSNR', ':6.2f')
    batch_time = AverageMeter('Time', ':6.3f')

    model.train()
    device = config['device_obj']
    use_amp = bool(config['train'].get('use_amp', True)) and device.type == 'cuda'
    clip_grad = float(config['train'].get('clip_grad', 0.0))

    dwt_loss_func = DWTForward(J=1, wave='haar').to(device)
    train_snrs = config['channel'].get('train_snrs', [10])
    if isinstance(train_snrs, (int, float)):
        train_snrs = [train_snrs]

    mse_loss = nn.MSELoss()
    l1_loss = nn.L1Loss()
    end = time.time()

    lambda_ll, lambda_hh, lambda_hh_fused = get_loss_weights(config, epoch)

    for i, images in enumerate(train_loader):
        images = images.to(device, non_blocking=True)
        current_snr = float(random.choice(train_snrs))
        optimizer.zero_grad(set_to_none=True)

        with get_autocast_context(device, use_amp):
            output_tuple = model(images, current_snr)
            x_rec, ll_pred, hh_pred, hh_fused, _ = unwrap_model_output(output_tuple)
            loss, l_ll_val, l_hh_val, l_hh_fused_val = compute_joint_loss(
                images,
                x_rec,
                ll_pred,
                hh_pred,
                hh_fused,
                criterion,
                dwt_loss_func,
                mse_loss,
                l1_loss,
                lambda_ll,
                lambda_hh,
                lambda_hh_fused,
            )

        scaler.scale(loss).backward()
        if clip_grad > 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip_grad)
        scaler.step(optimizer)
        scaler.update()

        cur_psnr = psnr(images.detach(), x_rec.detach().clamp(0.0, 1.0))
        losses.update(loss.item(), images.size(0))
        losses_ll.update(l_ll_val, images.size(0))
        losses_hh.update(l_hh_val, images.size(0))
        losses_hh_fused.update(l_hh_fused_val, images.size(0))
        psnrs.update(cur_psnr.item(), images.size(0))

        batch_time.update(time.time() - end)
        end = time.time()

        if i % config['experiment'].get('print_freq', 10) == 0:
            cur_lr = optimizer.param_groups[0]['lr']
            logger.info(
                f"Epoch[{epoch + 1}/{config['train']['epochs']}] "
                f"Iter[{i}/{len(train_loader)}] "
                f"SNR:{current_snr:>4.1f}dB "
                f"LR:{cur_lr:.1e} "
                f"Loss:{losses.val:.4f}/{losses.avg:.4f} "
                f"LL:{losses_ll.val:.4f} "
                f"HH:{losses_hh.val:.4f} "
                f"HHF:{losses_hh_fused.val:.4f} "
                f"PSNR:{psnrs.val:.2f}/{psnrs.avg:.2f} "
                f"Time:{batch_time.avg:.3f}s "
                f"CBR:{rate_info['cbr']:.6f}"
            )

    return {
        'loss': losses.avg,
        'll': losses_ll.avg,
        'hh': losses_hh.avg,
        'hh_fused': losses_hh_fused.avg,
        'psnr': psnrs.avg,
        'time': batch_time.avg,
    }


@torch.no_grad()
def validate(val_loader, model, config, logger, rate_info):
    """在多个 SNR 上做验证，返回平均 PSNR。"""
    model.eval()
    device = config['device_obj']
    test_snrs = config['channel'].get('test_snrs', [10])
    if isinstance(test_snrs, (int, float)):
        test_snrs = [test_snrs]
    crop_multiple = int(config['data'].get('val_mod_crop', 8))

    snr_psnr_dict = {snr: AverageMeter(f'PSNR@{snr}', ':6.2f') for snr in test_snrs}
    logger.info('-' * 88)
    logger.info(f"Start Validation | {format_rate_summary(rate_info)}")

    for images in val_loader:
        images = images.to(device, non_blocking=True)
        images = mod_crop_tensor(images, crop_multiple) 
        for snr in test_snrs:
            x_rec = model(images, snr)
            if isinstance(x_rec, tuple):
                x_rec = x_rec[0]
            x_rec = x_rec.clamp(0.0, 1.0)
            cur_psnr = psnr(images, x_rec)
            snr_psnr_dict[snr].update(cur_psnr.item(), images.size(0))

    logger.info('Validation Results:')
    logger.info('| SNR (dB) |  PSNR  |')
    logger.info('|----------|--------|')
    avg_psnr = 0.0
    for snr in sorted(test_snrs):
        val = snr_psnr_dict[snr].avg
        avg_psnr += val
        logger.info(f'| {snr:^8} | {val:^6.2f} |')
    avg_psnr /= len(test_snrs)
    logger.info('|----------|--------|')
    logger.info(f'| Average  | {avg_psnr:^6.2f} |')
    logger.info('-' * 88)
    return avg_psnr


def load_resume_if_needed(model, optimizer, scheduler, scaler, config, logger):
    """如有 resume checkpoint，则恢复训练状态。"""
    start_epoch = 0
    best_psnr = 0.0
    resume_path = config['train'].get('resume', '')
    if resume_path and os.path.isfile(resume_path):
        logger.info(f'Resuming from {resume_path}')
        checkpoint = torch.load(resume_path, map_location=config['device_obj'])
        start_epoch = checkpoint['epoch']
        best_psnr = checkpoint.get('best_psnr', 0.0)
        model.load_state_dict(checkpoint['state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer'])
        if 'scheduler' in checkpoint and checkpoint['scheduler'] is not None:
            scheduler.load_state_dict(checkpoint['scheduler'])
        if 'scaler' in checkpoint and checkpoint['scaler'] is not None and scaler.is_enabled():
            scaler.load_state_dict(checkpoint['scaler'])
        logger.info(f'Resumed epoch pointer: {start_epoch}, Best Avg PSNR so far: {best_psnr:.2f}')
    return start_epoch, best_psnr


def main():
    config = get_config()
    set_seed(config['experiment']['seed'])

    exp_name = build_experiment_name(config)
    exp_dir = os.path.join(config['experiment']['save_dir'], exp_name)

    is_resume = bool(config['train'].get('resume') and os.path.isfile(config['train']['resume']))
    if not is_resume:
        while os.path.exists(exp_dir):
            exp_name += '_new'
            exp_dir = os.path.join(config['experiment']['save_dir'], exp_name)
    else:
        exp_dir = os.path.dirname(os.path.abspath(config['train']['resume']))
        exp_name = os.path.basename(exp_dir)

    logger = get_logger(exp_dir)
    logger.info(f'Launching Experiment: {exp_name}')

    try:
        shutil.copy(config['experiment'].get('config_path', 'configs/config.yaml'), os.path.join(exp_dir, 'config.yaml'))
    except Exception:
        pass

    model = WaveMamba(config).to(config['device_obj'])
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f'Model Stats: Total={total_params/1e6:.2f}M, Trainable={trainable_params/1e6:.2f}M')
    log_run_summary(logger, config, model)

    criterion = nn.MSELoss().to(config['device_obj'])
    optimizer = optim.AdamW(
        model.parameters(),
        lr=float(config['train']['lr']),
        weight_decay=float(config['train']['weight_decay'])
    )
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=config['train']['epochs'],
        eta_min=float(config['train'].get('min_lr', 1e-6))
    )
    scaler = make_grad_scaler(config['device_obj'], bool(config['train'].get('use_amp', True)))

    train_loader, val_loader = build_dataloaders(config)
    rate_info = model.get_rate_summary((1, 3, int(config['data']['crop_size']), int(config['data']['crop_size'])))

    start_epoch, best_psnr = load_resume_if_needed(model, optimizer, scheduler, scaler, config, logger)

    val_every = int(config['train'].get('val_every', 10))
    logger.info(f'Validation frequency: every {val_every} epoch(s)')

    for epoch in range(start_epoch, config['train']['epochs']):
        train_stats = train_one_epoch(train_loader, model, criterion, optimizer, scaler, epoch, config, logger, rate_info)
        scheduler.step()

        do_validate = ((epoch + 1) % val_every == 0) or ((epoch + 1) == config['train']['epochs'])

        if do_validate:
            val_psnr = validate(val_loader, model, config, logger, rate_info)
            is_best = val_psnr > best_psnr
            best_psnr = max(val_psnr, best_psnr)
            logger.info(
                f"Epoch {epoch + 1} Summary | "
                f"TrainLoss={train_stats['loss']:.4f} | "
                f"TrainPSNR={train_stats['psnr']:.2f} | "
                f"ValPSNR={val_psnr:.2f} | "
                f"BestVal={best_psnr:.2f} | "
                f"CBR={rate_info['cbr']:.6f}"
            )
        else:
            val_psnr = None
            is_best = False
            logger.info(
                f"Epoch {epoch + 1} Summary | "
                f"TrainLoss={train_stats['loss']:.4f} | "
                f"TrainPSNR={train_stats['psnr']:.2f} | "
                f"Validation skipped (val_every={val_every}) | "
                f"BestVal={best_psnr:.2f} | "
                f"CBR={rate_info['cbr']:.6f}"
            )

        save_checkpoint({
            'epoch': epoch + 1,
            'state_dict': model.state_dict(),
            'best_psnr': best_psnr,
            'optimizer': optimizer.state_dict(),
            'scheduler': scheduler.state_dict(),
            'scaler': scaler.state_dict() if scaler.is_enabled() else None,
            'config': config,
            'last_val_psnr': val_psnr,
            'rate_info': rate_info,
        }, is_best, exp_dir)


if __name__ == '__main__':
    main()
