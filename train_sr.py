import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torch.cuda.amp import autocast, GradScaler
from PIL import Image
import torchvision.transforms as T
from tqdm import tqdm
from models.edsr import EDSR  # 确保你的 EDSR 模型定义在 models/edsr.py 中
import random
# --- 1. 数据集定义 ---
class VisDroneSRDataset(Dataset):
    def __init__(self, hr_dir, lr_dir, num_samples=150000):
        """
        hr_dir: 高分辨率小块路径
        lr_dir: 低分辨率小块路径
        num_samples: 每个 Epoch 实际参与训练的样本数
        """
        self.hr_dir = hr_dir
        self.lr_dir = lr_dir
        
        # 获取硬盘上所有的文件列表
        self.all_files = sorted([f for f in os.listdir(hr_dir) if f.endswith('.png')])
        
        # 如果硬盘上的块太多（比如50万个），我们只随机选一部分
        if len(self.all_files) > num_samples:
            print(f"检测到 {len(self.all_files)} 个 Patch，随机选取 {num_samples} 个进行本轮训练...")
            self.file_list = random.sample(self.all_files, num_samples)
        else:
            self.file_list = self.all_files
            
        self.transform = T.Compose([
            T.ToTensor(),
        ])

    def __len__(self):
        return len(self.file_list)

    def __getitem__(self, idx):
        name = self.file_list[idx]
        # 读取图片
        hr_img = Image.open(os.path.join(self.hr_dir, name)).convert('RGB')
        lr_img = Image.open(os.path.join(self.lr_dir, name)).convert('RGB')
        
        # --- 在线数据增强 (学术严谨性加分项) ---
        # 随机旋转和翻转：让 5w 个样本表现出 20w 个的效果
        if random.random() > 0.5:
            hr_img = hr_img.transpose(Image.FLIP_LEFT_RIGHT)
            lr_img = lr_img.transpose(Image.FLIP_LEFT_RIGHT)
            
        if random.random() > 0.5:
            # 随机旋转 90/180/270 度
            angle = random.choice([Image.ROTATE_90, Image.ROTATE_180, Image.ROTATE_270])
            hr_img = hr_img.transpose(angle)
            lr_img = lr_img.transpose(angle)

        return self.transform(lr_img), self.transform(hr_img)
# --- 2. 模型定义 (确保引用你之前的类) ---
# 这里假设你把 EDSR 和 ResBlock 类放在了同一个文件或 models/edsr.py 中

# --- 3. 训练主函数 ---
def main():
    # 配置参数
    HR_PATH = "./data/train_HR"
    LR_PATH = "./data/train_LR"
    CHECKPOINT_DIR = "./checkpoints"
    SCALE = 2
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)

    BATCH_SIZE = 32  # 4060 建议值
    EPOCHS = 20
    LR = 1e-4

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 数据准备
    dataset = VisDroneSRDataset(HR_PATH, LR_PATH)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=4, pin_memory=True)

    # 模型实例化
    model = EDSR(n_resblocks=16, n_feats=64, scale=SCALE).to(device)
    criterion = nn.L1Loss()
    optimizer = optim.Adam(model.parameters(), lr=LR)
    scaler = GradScaler()

    print(f"开始训练，设备: {device}, 样本数: {len(dataset)}")

    for epoch in range(EPOCHS):
        model.train()
        epoch_loss = 0
        loop = tqdm(loader, leave=True)
        
        for lr_img, hr_img in loop:
            lr_img, hr_img = lr_img.to(device), hr_img.to(device)
            
            optimizer.zero_grad()
            with autocast():
                sr_img = model(lr_img)
                loss = criterion(sr_img, hr_img)
            
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            epoch_loss += loss.item()
            loop.set_description(f"Epoch [{epoch+1}/{EPOCHS}]")
            loop.set_postfix(loss=loss.item())

        # 每个 Epoch 保存一次权重
        if (epoch + 1) % 5 == 0:
            torch.save(model.state_dict(), f"{CHECKPOINT_DIR}/edsr_epoch{epoch+1}.pth")
            print(f"Saved checkpoint to {CHECKPOINT_DIR}")

if __name__ == "__main__":
    main()
