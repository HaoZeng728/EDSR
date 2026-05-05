import os
import torch
import cv2
import numpy as np
from tqdm import tqdm
import torchvision.transforms as T
from models.edsr import EDSR  # 确保你的模型定义文件路径正确

def main():
    # --- 1. 路径配置 ---
    HR_IMG_DIR = "data_test\\big_HR" # 原始高分辨率图
    SAVE_LR_DIR = "data_test\\big_LR"   # 存放 2x 下采样图
    SAVE_SR_DIR = "data_test\\big_SR"   # 存放 EDSR 超分后的图
    WEIGHTS_PATH = "./checkpoints/edsr_epoch20.pth" # 你的模型权重
    
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    SCALE = 2

    os.makedirs(SAVE_LR_DIR, exist_ok=True)
    os.makedirs(SAVE_SR_DIR, exist_ok=True)

    # --- 2. 加载模型 ---
    model = EDSR(n_resblocks=16, n_feats=64, scale=SCALE).to(DEVICE)
    # 加载权重
    checkpoint = torch.load(WEIGHTS_PATH, map_location=DEVICE)
    # 如果保存时用了字典，这里取 ['model_state_dict']
    if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)
    
    model.eval()
    print(f"模型已加载，正在使用 {DEVICE} 处理图像...")

    # --- 3. 循环处理 ---
    img_names = [f for f in os.listdir(HR_IMG_DIR) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    
    transform = T.ToTensor()

    for name in tqdm(img_names):
        # A. 读取原始 HR 图像
        hr_path = os.path.join(HR_IMG_DIR, name)
        hr_img = cv2.imread(hr_path)
        if hr_img is None: continue
        h, w = hr_img.shape[:2]

        # B. 生成并保存 LR (4x 下采样)
        # 注意：为了让 PixelShuffle 正常工作，LR 的尺寸必须是整数，这里强制对齐
        lr_h, lr_w = h // SCALE, w // SCALE
        lr_img = cv2.resize(hr_img, (lr_w, lr_h), interpolation=cv2.INTER_CUBIC)
        cv2.imwrite(os.path.join(SAVE_LR_DIR, name), lr_img)

        # C. 使用模型生成 SR
        # 转为 RGB 并转 Tensor
        lr_rgb = cv2.cvtColor(lr_img, cv2.COLOR_BGR2RGB)
        input_tensor = transform(lr_rgb).unsqueeze(0).to(DEVICE)

        with torch.no_grad():
            # 使用半精度推理可以节省 4060 的显存，如果报错请删掉 .half()
            # input_tensor = input_tensor.half()
            # model = model.half()
            sr_tensor = model(input_tensor)

        # D. 保存 SR 图像
        # Tensor [1, 3, H, W] -> Numpy [H, W, 3]
        sr_img = sr_tensor.squeeze().cpu().clamp(0, 1).numpy()
        sr_img = (sr_img.transpose(1, 2, 0) * 255).astype(np.uint8)
        sr_img = cv2.cvtColor(sr_img, cv2.COLOR_RGB2BGR)
        
        # 强制将 SR resize 到原始 HR 的尺寸（处理 1 像素的舍入误差）
        if sr_img.shape[:2] != (h, w):
            sr_img = cv2.resize(sr_img, (w, h), interpolation=cv2.INTER_LANCZOS4)
            
        cv2.imwrite(os.path.join(SAVE_SR_DIR, name), sr_img)

    print(f"\n处理完成！")
    print(f"LR 目录: {SAVE_LR_DIR}")
    print(f"SR 目录: {SAVE_SR_DIR}")

if __name__ == "__main__":
    main()
