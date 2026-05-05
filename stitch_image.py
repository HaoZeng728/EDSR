import os
import cv2
import numpy as np
from tqdm import tqdm
import re

def reconstruct_single_image(patch_dir, base_name, target_shape, patch_size=192, stride=96):
    h, w, c = target_shape
    canvas = np.zeros((h, w, c), dtype=np.float32)
    weight_map = np.zeros((h, w, c), dtype=np.float32)

    # 1. 自动获取该图片的所有 patch 文件
    # 匹配模式：base_name + _p + 数字 + .png
    all_patches = [f for f in os.listdir(patch_dir) if f.startswith(f"{base_name}_p")]
    
    if not all_patches:
        return None

    # 2. 按照裁剪时的逻辑重新模拟坐标
    # 必须保证这里的循环逻辑与 preprocess.py 完全一致！
    idx = 0
    # 注意：preprocess.py 里是用全局 count 命名的
    # 我们需要先拿到这张图对应的所有 patch，按文件名里的数字排序
    all_patches.sort(key=lambda x: int(re.findall(r'_p(\+?\d+)', x)[0]))

    patch_idx = 0
    for y in range(0, h - patch_size + 1, stride):
        for x in range(0, w - patch_size + 1, stride):
            if patch_idx >= len(all_patches):
                break
                
            patch_path = os.path.join(patch_dir, all_patches[patch_idx])
            patch = cv2.imread(patch_path)
            
            if patch is not None:
                patch = patch.astype(np.float32)
                canvas[y:y+patch_size, x:x+patch_size, :] += patch
                weight_map[y:y+patch_size, x:x+patch_size, :] += 1.0
            
            patch_idx += 1

    # 3. 加权平均
    # 只要被覆盖过的地方，就除以权重；没覆盖的地方保持 0
    final_img = np.where(weight_map > 0, canvas / weight_map, 0)
    return final_img.astype(np.uint8)

def main():
    # --- 请确保路径正确 ---
    SR_PATCH_DIR = "./data/val_SR"      # SR 小块路径
    RAW_IMG_DIR = r"E:\yolov11\Visdrone\VisDrone2019-DET-val\VisDrone2019-DET-val\images"
    SAVE_DIR = "./data/reconstructed_SR"
    os.makedirs(SAVE_DIR, exist_ok=True)

    raw_images = [f for f in os.listdir(RAW_IMG_DIR) if f.lower().endswith(('.jpg', '.png'))]
    
    print(f"开始重建，目标文件夹: {SAVE_DIR}")
    for img_name in tqdm(raw_images):
        base_name = os.path.splitext(img_name)[0]
        ref_img = cv2.imread(os.path.join(RAW_IMG_DIR, img_name))
        if ref_img is None: continue
        
        # 重建
        res = reconstruct_single_image(SR_PATCH_DIR, base_name, ref_img.shape)
        
        if res is not None:
            cv2.imwrite(os.path.join(SAVE_DIR, f"{base_name}_SR.png"), res)
        else:
            print(f"警告: 未找到 {base_name} 的 patch，跳过。")

if __name__ == "__main__":
    main()