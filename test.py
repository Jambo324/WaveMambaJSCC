# import argparse
# import os
# from datetime import datetime

# import torch
# import yaml
# from PIL import Image
# from pytorch_msssim import ms_ssim
# from torch.utils.data import DataLoader, Dataset
# import torchvision.transforms.functional as TF
# from torchvision.utils import save_image
# from tqdm import tqdm

# from models.wave_mamba import WaveMamba

# try:
#     import lpips
# except ImportError:
#     lpips = None


# class ModCrop(object):
#     def __init__(self, modulo=8):
#         self.modulo = modulo

#     def __call__(self, img):
#         w, h = img.size
#         w = w - (w % self.modulo)
#         h = h - (h % self.modulo)
#         return img.crop((0, 0, w, h))


# class TestDataset(Dataset):
#     def __init__(self, data_dir, crop_size=None, modulo=8, crop_pos="center"):
#         self.data_dir = data_dir
#         self.image_files = sorted(
#             [f for f in os.listdir(data_dir) if f.lower().endswith((".png", ".jpg", ".jpeg", ".bmp"))]
#         )
#         self.crop_size = crop_size
#         self.modulo = modulo
#         self.crop_pos = crop_pos

#     def __len__(self):
#         return len(self.image_files)

#     def __getitem__(self, idx):
#         img_name = self.image_files[idx]
#         img_path = os.path.join(self.data_dir, img_name)
#         image = Image.open(img_path).convert("RGB")

#         if self.crop_size is not None:
#             w, h = image.size
#             th, tw = self.crop_size, self.crop_size

#             if self.crop_pos == "center":
#                 image = TF.center_crop(image, (th, tw))
#             elif self.crop_pos == "top_left":
#                 image = TF.crop(image, top=0, left=0, height=th, width=tw)
#             elif self.crop_pos == "top_right":
#                 image = TF.crop(image, top=0, left=w - tw, height=th, width=tw)
#             elif self.crop_pos == "bottom_left":
#                 image = TF.crop(image, top=h - th, left=0, height=th, width=tw)
#             elif self.crop_pos == "bottom_right":
#                 image = TF.crop(image, top=h - th, left=w - tw, height=th, width=tw)
#             elif "," in self.crop_pos:
#                 top_coord, left_coord = map(int, self.crop_pos.split(","))
#                 image = TF.crop(image, top=top_coord, left=left_coord, height=th, width=tw)
#             else:
#                 image = TF.center_crop(image, (th, tw))
#         else:
#             w, h = image.size
#             w = w - (w % self.modulo)
#             h = h - (h % self.modulo)
#             image = image.crop((0, 0, w, h))

#         image = TF.to_tensor(image)
#         return image, img_name


# def calculate_psnr(img1, img2):
#     mse = torch.mean((img1 - img2) ** 2)
#     if mse.item() == 0:
#         return 100.0
#     return (10.0 * torch.log10(1.0 / mse)).item()


# def load_checkpoint_safely(model, checkpoint_path, device):
#     checkpoint = torch.load(checkpoint_path, map_location=device)
#     state_dict = checkpoint.get("state_dict", checkpoint)

#     new_state_dict = {}
#     for k, v in state_dict.items():
#         new_key = k.replace("module.", "") if k.startswith("module.") else k
#         new_state_dict[new_key] = v

#     model.load_state_dict(new_state_dict, strict=True)
#     return checkpoint


# def parse_args():
#     DEFAULT_EXP = "checkpoints/Wave_CC/JNU/AWGN/Full-V2_MSE_FeatAdapt_PowerSNRContent_RandSNR_C48"
#     DEFAULT_SNR = 7.0
#     DEFAULT_CROP_POS = "center"
#     DEFAULT_SAVE_IMGS = 1
#     DEFAULT_FULL_RES = 0
#     DEFAULT_SAVE_DIR = "./results"
#     DEFAULT_SAVE_LATENTS = 1
#     DEFAULT_LATENT_DIR = "./latent_dump"

#     parser = argparse.ArgumentParser(description="WaveMamba Testing Script")
#     parser.add_argument("--config", type=str, default=DEFAULT_EXP + "/config.yaml", help="配置文件路径")
#     parser.add_argument("--checkpoint", type=str, default=DEFAULT_EXP + "/model_best.pth", help="训练好的权重路径")
#     parser.add_argument("--snr", type=float, default=DEFAULT_SNR, help="测试信噪比 (dB)")
#     parser.add_argument("--save_dir", type=str, default=DEFAULT_SAVE_DIR, help="结果保存目录")
#     parser.add_argument("--save_imgs", type=int, default=DEFAULT_SAVE_IMGS, help="是否保存图 (1=是, 0=否)")
#     parser.add_argument("--full_res", type=int, default=DEFAULT_FULL_RES, help="全分辨率测试 (1=是, 0=否)")
#     parser.add_argument("--crop_pos", type=str, default=DEFAULT_CROP_POS, help="裁剪位置")
#     parser.add_argument("--save_latents", type=int, default=DEFAULT_SAVE_LATENTS, help="是否保存 z_ll / z_hh (1=是, 0=否)")
#     parser.add_argument("--latent_dir", type=str, default=DEFAULT_LATENT_DIR, help="latent 保存目录")

#     return parser.parse_args()


# def main():
#     args = parse_args()

#     save_imgs_flag = bool(args.save_imgs)
#     full_res_flag = bool(args.full_res)
#     save_latents_flag = bool(args.save_latents)

#     with open(args.config, "r", encoding="utf-8") as f:
#         config = yaml.safe_load(f)

#     gpu_id = config.get("device", {}).get("gpu_id", 0)
#     if torch.cuda.is_available():
#         device = torch.device(f"cuda:{gpu_id}")
#         torch.cuda.set_device(device)
#     else:
#         device = torch.device("cpu")

#     test_dir = config["data"].get("test_dir", "./data/Kodak")
#     crop_size = None if full_res_flag else config["data"].get("crop_size", 256)
#     num_workers = config["data"].get("workers", 4)

#     exp_folder = os.path.basename(os.path.dirname(os.path.abspath(args.checkpoint)))
#     model_filename = os.path.basename(args.checkpoint)
#     model_id = f"{exp_folder}/{model_filename}"

#     save_path = os.path.join(args.save_dir, f"{exp_folder}_SNR{int(args.snr)}_{args.crop_pos}")
#     if save_imgs_flag:
#         os.makedirs(save_path, exist_ok=True)

#     latent_save_path = os.path.join(args.latent_dir, f"{exp_folder}_SNR{int(args.snr)}_{args.crop_pos}")
#     if save_latents_flag:
#         os.makedirs(latent_save_path, exist_ok=True)

#     print(f"Start Testing: {model_id}")
#     print(f"   SNR          : {args.snr} dB")
#     print(f"   Device       : {device}")
#     print(f"   Data         : {test_dir}")
#     print(
#         f"   Crop Mode    : "
#         f"{'Full Resolution (Mod 8)' if crop_size is None else f'{crop_size}x{crop_size} ({args.crop_pos})'}"
#     )
#     print(f"   Save Images  : {save_imgs_flag}")
#     print(f"   Save Latents : {save_latents_flag}")

#     model = WaveMamba(config).to(device)
#     load_checkpoint_safely(model, args.checkpoint, device)
#     model.eval()

#     model.return_power_ratio = True

#     stat_h = crop_size if crop_size is not None else 512
#     stat_w = crop_size if crop_size is not None else 768
#     rate_info = model.get_rate_summary((1, 3, stat_h, stat_w))
#     print(f"   CBR          : {rate_info['cbr']:.6f}")
#     print(f"   Compression  : {rate_info['compression_ratio']:.2f}x")

#     loss_fn_lpips = None
#     if lpips is not None:
#         loss_fn_lpips = lpips.LPIPS(net="alex").to(device)
#         loss_fn_lpips.eval()

#     test_ds = TestDataset(data_dir=test_dir, crop_size=crop_size, modulo=8, crop_pos=args.crop_pos)
#     test_loader = DataLoader(
#         test_ds,
#         batch_size=1,
#         shuffle=False,
#         num_workers=num_workers,
#         pin_memory=torch.cuda.is_available(),
#     )

#     avg_psnr = 0.0
#     avg_msssim = 0.0
#     avg_lpips = 0.0
#     avg_ll_ratio = 0.0

#     with torch.no_grad():
#         for images, img_names in tqdm(test_loader, desc="Evaluating"):
#             images = images.to(device, non_blocking=True)
#             current_snr = torch.tensor([args.snr], dtype=torch.float32, device=device)

#             output = model(images, current_snr, return_latent=True)

#             x_rec = None
#             ll_ratio = model.static_ll_ratio
#             z_ll, z_hh = None, None

#             if isinstance(output, tuple):
#                 if len(output) == 4:
#                     # return_power_ratio=True 且 return_latent=True
#                     x_rec, ll_ratio, z_ll, z_hh = output
#                 elif len(output) == 3:
#                     # return_latent=True, 但没有返回功率比
#                     x_rec, z_ll, z_hh = output
#                 elif len(output) == 2:
#                     x_rec, ll_ratio = output
#                 else:
#                     x_rec = output[0]
#             else:
#                 x_rec = output

#             x_rec = torch.clamp(x_rec, 0.0, 1.0)

#             avg_psnr += calculate_psnr(images, x_rec)
#             avg_msssim += ms_ssim(images, x_rec, data_range=1.0, size_average=True).item()
#             avg_ll_ratio += ll_ratio

#             if loss_fn_lpips is not None:
#                 img_lpips = images * 2.0 - 1.0
#                 rec_lpips = x_rec * 2.0 - 1.0
#                 avg_lpips += loss_fn_lpips(img_lpips, rec_lpips).item()

#             if save_imgs_flag:
#                 save_image(x_rec, os.path.join(save_path, img_names[0]))

#             if save_latents_flag and z_ll is not None and z_hh is not None:
#                 latent_file = os.path.splitext(img_names[0])[0] + ".pt"
#                 torch.save(
#                     {
#                         "img_name": img_names[0],
#                         "snr": float(args.snr),
#                         "z_ll": z_ll.cpu(),
#                         "z_hh": z_hh.cpu(),
#                     },
#                     os.path.join(latent_save_path, latent_file),
#                 )

#     n = len(test_loader)
#     avg_psnr /= n
#     avg_msssim /= n
#     avg_lpips = avg_lpips / n if loss_fn_lpips is not None else float("nan")
#     avg_ll_ratio /= n

#     print("\n" + "=" * 68)
#     print("Final Test Report")
#     print(f"   Model ID     : {model_id}")
#     print(f"   SNR          : {args.snr} dB")
#     print(f"   CBR          : {rate_info['cbr']:.6f}")
#     print(f"   Compression  : {rate_info['compression_ratio']:.2f}x")
#     print("-" * 68)
#     print(f"   PSNR         : {avg_psnr:.4f} dB")
#     print(f"   MS-SSIM      : {avg_msssim:.4f}")
#     if loss_fn_lpips is not None:
#         print(f"   LPIPS        : {avg_lpips:.4f}")
#     print(f"   LF Ratio     : {avg_ll_ratio * 100:.2f}%")
#     print("=" * 68 + "\n")

#     os.makedirs(args.save_dir, exist_ok=True)
#     log_file = os.path.join(args.save_dir, "test_log.txt")
#     timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
#     with open(log_file, "a", encoding="utf-8") as f:
#         f.write(
#             f"[{timestamp}] Model: {model_id} | "
#             f"Data: {test_dir} | "
#             f"Crop: {args.crop_pos} | "
#             f"GPU: {gpu_id if torch.cuda.is_available() else 'CPU'} | "
#             f"SNR: {args.snr} | "
#             f"CBR: {rate_info['cbr']:.6f} | "
#             f"PSNR: {avg_psnr:.4f} | "
#             f"MS-SSIM: {avg_msssim:.4f} | "
#             f"LPIPS: {avg_lpips:.4f} | "
#             f"LF_Ratio: {avg_ll_ratio:.4f}\n"
#         )
#     print(f"Result successfully saved to {log_file}")


# if __name__ == '__main__':
#     main()

import argparse
import os

import torch
import yaml
from PIL import Image
from torch.utils.data import DataLoader, Dataset
import torchvision.transforms.functional as TF
from tqdm import tqdm

from models.wave_mamba import WaveMamba


class TestDataset(Dataset):
    def __init__(self, data_dir, crop_size=None, modulo=8, crop_pos="center"):
        self.data_dir = data_dir
        self.image_files = sorted(
            [f for f in os.listdir(data_dir) if f.lower().endswith((".png", ".jpg", ".jpeg", ".bmp"))]
        )
        self.crop_size = crop_size
        self.modulo = modulo
        self.crop_pos = crop_pos

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        img_name = self.image_files[idx]
        img_path = os.path.join(self.data_dir, img_name)
        image = Image.open(img_path).convert("RGB")

        if self.crop_size is not None:
            w, h = image.size
            th, tw = self.crop_size, self.crop_size

            if self.crop_pos == "center":
                image = TF.center_crop(image, (th, tw))
            elif self.crop_pos == "top_left":
                image = TF.crop(image, top=0, left=0, height=th, width=tw)
            elif self.crop_pos == "top_right":
                image = TF.crop(image, top=0, left=w - tw, height=th, width=tw)
            elif self.crop_pos == "bottom_left":
                image = TF.crop(image, top=h - th, left=0, height=th, width=tw)
            elif self.crop_pos == "bottom_right":
                image = TF.crop(image, top=h - th, left=w - tw, height=th, width=tw)
            elif "," in self.crop_pos:
                top_coord, left_coord = map(int, self.crop_pos.split(","))
                image = TF.crop(image, top=top_coord, left=left_coord, height=th, width=tw)
            else:
                image = TF.center_crop(image, (th, tw))
        else:
            w, h = image.size
            w = w - (w % self.modulo)
            h = h - (h % self.modulo)
            image = image.crop((0, 0, w, h))

        image = TF.to_tensor(image)
        return image, img_name


def load_checkpoint_safely(model, checkpoint_path):
    # 始终先加载到 CPU，避免 checkpoint 额外吃 GPU 显存
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    state_dict = checkpoint.get("state_dict", checkpoint)

    new_state_dict = {}
    for k, v in state_dict.items():
        new_key = k.replace("module.", "") if k.startswith("module.") else k
        new_state_dict[new_key] = v

    model.load_state_dict(new_state_dict, strict=True)
    return checkpoint


def parse_args():
    DEFAULT_EXP = "checkpoints/Wave_CC/JNU/AWGN/Full-V2_MSE_FeatAdapt_PowerSNRContent_RandSNR_C48"
    DEFAULT_SNR = 7.0
    DEFAULT_CROP_POS = "center"
    DEFAULT_SAVE_IMGS = 0
    DEFAULT_FULL_RES = 0
    DEFAULT_SAVE_DIR = "./results"
    DEFAULT_SAVE_LATENTS = 1
    DEFAULT_LATENT_DIR = "./latent_dump"

    parser = argparse.ArgumentParser(description="WaveMamba Latent Dump Script")
    parser.add_argument("--config", type=str, default=DEFAULT_EXP + "/config.yaml", help="配置文件路径")
    parser.add_argument("--checkpoint", type=str, default=DEFAULT_EXP + "/model_best.pth", help="训练好的权重路径")
    parser.add_argument("--snr", type=float, default=DEFAULT_SNR, help="测试信噪比 (dB)")
    parser.add_argument("--save_dir", type=str, default=DEFAULT_SAVE_DIR, help="结果保存目录")
    parser.add_argument("--save_imgs", type=int, default=DEFAULT_SAVE_IMGS, help="是否保存图 (1=是, 0=否)")
    parser.add_argument("--full_res", type=int, default=DEFAULT_FULL_RES, help="全分辨率测试 (1=是, 0=否)")
    parser.add_argument("--crop_pos", type=str, default=DEFAULT_CROP_POS, help="裁剪位置")
    parser.add_argument("--save_latents", type=int, default=DEFAULT_SAVE_LATENTS, help="是否保存 z_ll / z_hh (1=是, 0=否)")
    parser.add_argument("--latent_dir", type=str, default=DEFAULT_LATENT_DIR, help="latent 保存目录")

    # 新增：手动指定逻辑 GPU
    parser.add_argument("--gpu_id", type=int, default=None, help="逻辑 GPU 编号，例如 0/1")
    return parser.parse_args()


def print_cuda_info():
    print("CUDA_VISIBLE_DEVICES =", os.environ.get("CUDA_VISIBLE_DEVICES"))
    print("torch.cuda.is_available() =", torch.cuda.is_available())

    if torch.cuda.is_available():
        print("torch.cuda.device_count() =", torch.cuda.device_count())
        for i in range(torch.cuda.device_count()):
            try:
                free_bytes, total_bytes = torch.cuda.mem_get_info(i)
                print(
                    f"[logical cuda:{i}] {torch.cuda.get_device_name(i)} | "
                    f"free={free_bytes / 1024**3:.2f} GB / total={total_bytes / 1024**3:.2f} GB"
                )
            except Exception as e:
                print(f"[logical cuda:{i}] {torch.cuda.get_device_name(i)} | mem_get_info failed: {e}")


def select_device(args, config):
    if not torch.cuda.is_available():
        return torch.device("cpu"), None

    gpu_id = args.gpu_id if args.gpu_id is not None else config.get("device", {}).get("gpu_id", 0)

    device_count = torch.cuda.device_count()
    if gpu_id < 0 or gpu_id >= device_count:
        raise ValueError(
            f"请求的 gpu_id={gpu_id} 超出当前可见 GPU 范围 [0, {device_count - 1}]。"
            f" 当前 CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')}"
        )

    torch.cuda.set_device(gpu_id)
    device = torch.device(f"cuda:{gpu_id}")
    return device, gpu_id


def main():
    args = parse_args()

    save_imgs_flag = bool(args.save_imgs)
    full_res_flag = bool(args.full_res)
    save_latents_flag = bool(args.save_latents)

    with open(args.config, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    print_cuda_info()
    device, gpu_id = select_device(args, config)

    test_dir = config["data"].get("test_dir", "./data/Kodak")
    crop_size = None if full_res_flag else config["data"].get("crop_size", 256)
    num_workers = config["data"].get("workers", 2)

    exp_folder = os.path.basename(os.path.dirname(os.path.abspath(args.checkpoint)))
    save_path = os.path.join(args.save_dir, f"{exp_folder}_SNR{int(args.snr)}_{args.crop_pos}")
    latent_save_path = os.path.join(args.latent_dir, f"{exp_folder}_SNR{int(args.snr)}_{args.crop_pos}")

    if save_imgs_flag:
        os.makedirs(save_path, exist_ok=True)
    if save_latents_flag:
        os.makedirs(latent_save_path, exist_ok=True)

    print(f"Start Latent Dump: {exp_folder}")
    print(f"   SNR          : {args.snr} dB")
    print(f"   Device       : {device}")
    print(f"   GPU ID       : {gpu_id if gpu_id is not None else 'CPU'}")
    print(f"   Data         : {test_dir}")
    print(
        f"   Crop Mode    : "
        f"{'Full Resolution (Mod 8)' if crop_size is None else f'{crop_size}x{crop_size} ({args.crop_pos})'}"
    )
    print(f"   Save Latents : {save_latents_flag}")

    # 这里如果还 OOM，基本说明目标卡本身空闲显存就不够
    model = WaveMamba(config).to(device)
    load_checkpoint_safely(model, args.checkpoint)
    model.eval()

    if hasattr(model, "return_power_ratio"):
        model.return_power_ratio = False

    test_ds = TestDataset(data_dir=test_dir, crop_size=crop_size, modulo=8, crop_pos=args.crop_pos)
    test_loader = DataLoader(
        test_ds,
        batch_size=1,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    with torch.no_grad():
        for images, img_names in tqdm(test_loader, desc="Dumping Latents"):
            images = images.to(device, non_blocking=True)
            current_snr = torch.tensor([args.snr], dtype=torch.float32, device=device)

            x_rec, z_ll, z_hh = model(images, current_snr, return_latent=True)

            if save_latents_flag:
                latent_file = os.path.splitext(img_names[0])[0] + ".pt"
                torch.save(
                    {
                        "img_name": img_names[0],
                        "snr": float(args.snr),
                        "z_ll": z_ll.detach().cpu(),
                        "z_hh": z_hh.detach().cpu(),
                    },
                    os.path.join(latent_save_path, latent_file),
                )

            print(f"{img_names[0]} | z_ll: {tuple(z_ll.shape)} | z_hh: {tuple(z_hh.shape)}")

            del x_rec, z_ll, z_hh, images, current_snr
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    print(f"Latents saved to: {latent_save_path}")


if __name__ == '__main__':
    main()
