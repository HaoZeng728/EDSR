import os
import cv2
import numpy as np
from tqdm import tqdm
import random

def process_and_save(image_files, input_dir, save_hr_dir, save_lr_dir, scale, patch_size, stride, desc):
    """提取 Patch 并保存的通用函数"""
    os.makedirs(save_hr_dir, exist_ok=True)
    os.makedirs(save_lr_dir, exist_ok=True)
    
    total_patches = 0
    for img_name in tqdm(image_files, desc=desc):
        img_path = os.path.join(input_dir, img_name)
        hr_img = cv2.imread(img_path)
        if hr_img is None: continue

        h, w, _ = hr_img.shape
        base_name = os.path.splitext(img_name)[0]

        # 滑动窗口裁剪
        patch_count = 0
        for y in range(0, h - patch_size + 1, stride):
            for x in range(0, w - patch_size + 1, stride):
                hr_patch = hr_img[y:y + patch_size, x:x + patch_size, :]
                
                # 生成 LR Patch (Bicubic 下采样)
                lr_patch = cv2.resize(hr_patch, (patch_size // scale, patch_size // scale), 
                                      interpolation=cv2.INTER_CUBIC)

                # 保存文件名：原图名 + 第几个patch
                cv_name = f"{base_name}_p{patch_count}.png"
                cv2.imwrite(os.path.join(save_hr_dir, cv_name), hr_patch)
                cv2.imwrite(os.path.join(save_lr_dir, cv_name), lr_patch)
                
                patch_count += 1
                total_patches += 1
    return total_patches

def split_and_preprocess(input_dir, base_save_dir, val_ratio=0.1, scale=2, patch_size=160, stride=160):
    # 1. 获取所有图片并打乱顺序
    all_image_files = [f for f in os.listdir(input_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    
    # 固定随机种子，确保你、我、甚至评审老师运行的结果都一致
    random.seed(42)  
    random.shuffle(all_image_files)

    # 2. 计算切分索引 (取 10% 做验证)
    val_count = int(len(all_image_files) * val_ratio)
    val_files = all_image_files[:val_count]
    train_files = all_image_files[val_count:]

    print(f"--- 数据切分统计 ---")
    print(f"总原始图片数: {len(all_image_files)}")
    print(f"训练集图片数: {len(train_files)} (90%)")
    print(f"验证集图片数: {len(val_files)} (10%)")
    print(f"--------------------\n")

    # 3. 处理训练集
    train_patch_total = process_and_save(
        train_files, input_dir, 
        os.path.join(base_save_dir, "train_HR"), 
        os.path.join(base_save_dir, "train_LR"), 
        scale, patch_size, stride, "正在生成训练集 Patch"
    )

    # 4. 处理验证集
    # 提示：验证集可以把 stride 调大到 192 (即 patch_size)，这样不重叠，生成速度更快且评估不冗余
    val_patch_total = process_and_save(
        val_files, input_dir, 
        os.path.join(base_save_dir, "val_HR"), 
        os.path.join(base_save_dir, "val_LR"), 
        scale, patch_size, patch_size, "正在生成验证集 Patch"
    )

    print(f"\n--- 处理完成报告 ---")
    print(f"训练集 Patch 总数: {train_patch_total}")
    print(f"验证集 Patch 总数: {val_patch_total}")
    print(f"所有数据已保存在: {os.path.abspath(base_save_dir)}")

if __name__ == "__main__":
    # 你的实际路径
    RAW_IMAGES = r"E:\yolov11\Visdrone\SR_yolo\sr\images"
    BASE_DATA_DIR = "./data" 
    
    split_and_preprocess(RAW_IMAGES, BASE_DATA_DIR, val_ratio=0.1, scale=2)