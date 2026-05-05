import torch
import yaml
from torch.utils.data import DataLoader
from models.wave_mamba import WaveMamba
from test import TestDataset, load_checkpoint_safely
from tqdm import tqdm

def main():
    # 填入你最好的那个模型的 config 和 weight 路径
    config_path = "checkpoints/Wave_CC/JNU/AWGN/Full-V2_MSE_FeatAdapt_PowerSNRContent_RandSNR_C24/config.yaml"
    weight_path = "checkpoints/Wave_CC/JNU/AWGN/Full-V2_MSE_FeatAdapt_PowerSNRContent_RandSNR_C24/model_best.pth"
    test_dir = "./data/JnuDataSet/test1"
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    model = WaveMamba(config).to(device)
    load_checkpoint_safely(model, weight_path, device)
    model.eval()
    
    # 开启刚才注入的分析开关
    model.return_power_ratio = True 

    test_ds = TestDataset(data_dir=test_dir, crop_size=256)
    test_loader = DataLoader(test_ds, batch_size=1, shuffle=False)

    snrs_to_test = [1.0, 4.0, 7.0, 10.0, 13.0]
    results = []

    with torch.no_grad():
        for snr in snrs_to_test:
            current_snr = torch.tensor([snr], dtype=torch.float32, device=device)
            total_ll_ratio = 0.0
            
            for images, _ in tqdm(test_loader, desc=f"Testing SNR={snr}dB"):
                images = images.to(device)
                _, ll_ratio = model(images, current_snr)
                total_ll_ratio += ll_ratio
                
            avg_ll_ratio = total_ll_ratio / len(test_loader)
            results.append(avg_ll_ratio)
            print(f"✅ SNR {snr:2.0f} dB -> Average LF Power Ratio: {avg_ll_ratio * 100:.2f}%")

    print("\n🚀 最终可用于画图的数据:")
    print(f"snrs = [1, 4, 7, 10, 13]")
    print(f"lf_ratios = {[round(r, 4) for r in results]}")

if __name__ == '__main__':
    main()