

import cv2
import os
import math

# === 配置参数 ===
INPUT_IMG_DIR = r'E:\yolov11\Visdrone\Visdrone_all\images'
INPUT_LAB_DIR = r'E:\yolov11\Visdrone\Visdrone_all\annotations'
OUTPUT_IMG_DIR = r'E:\yolov11\Visdrone\Visdrone_all\clip_images'
OUTPUT_LAB_DIR = r'E:\yolov11\Visdrone\Visdrone_all\clip_annotations'
SLICE_SIZE = 640        
OVERLAP_RATIO = 0.2     
IOB_THRESHOLD = 0.3     

def slice_visdrone():
    if not os.path.exists(OUTPUT_IMG_DIR): os.makedirs(OUTPUT_IMG_DIR, exist_ok=True)
    if not os.path.exists(OUTPUT_LAB_DIR): os.makedirs(OUTPUT_LAB_DIR, exist_ok=True)

    image_files = [f for f in os.listdir(INPUT_IMG_DIR) if f.lower().endswith(('.jpg', '.png', '.jpeg'))]
    stride = int(SLICE_SIZE * (1 - OVERLAP_RATIO))

    for img_name in image_files:
        print(f"Processing {img_name}...")
        img_path = os.path.join(INPUT_IMG_DIR, img_name)
        ann_path = os.path.join(INPUT_LAB_DIR, os.path.splitext(img_name)[0] + '.txt')
        
        if not os.path.exists(ann_path):
            print(f"Warning: Annotation not found for {img_name}, skipping.")
            continue

        img = cv2.imread(img_path)
        if img is None: continue
        h, w, _ = img.shape

        # 增强型读取逻辑
        lines = []
        with open(ann_path, 'r') as f:
            for line in f:
                clean_line = line.strip()
                if not clean_line: continue # 跳过空行
                
                # 兼容逗号或空格分隔
                parts = clean_line.replace('\t', ',').replace(' ', ',').split(',')
                parts = [p for p in parts if p] # 移除多余空格分割出的空元素
                
                if len(parts) < 8: # VisDrone 标注至少有 8 列
                    continue
                lines.append(parts)

        # 循环切片逻辑
        nx = math.ceil((w - SLICE_SIZE) / stride) + 1 if w > SLICE_SIZE else 1
        ny = math.ceil((h - SLICE_SIZE) / stride) + 1 if h > SLICE_SIZE else 1

        for i in range(nx):
            for j in range(ny):
                x1 = i * stride
                y1 = j * stride
                x2 = x1 + SLICE_SIZE
                y2 = y1 + SLICE_SIZE
                
                # 边界对齐
                if x2 > w:
                    x2 = w
                    x1 = max(0, w - SLICE_SIZE)
                if y2 > h:
                    y2 = h
                    y1 = max(0, h - SLICE_SIZE)

                slice_w = x2 - x1
                slice_h = y2 - y1
                if slice_w <= 0 or slice_h <= 0:
                    continue

                slice_img = img[int(y1):int(y2), int(x1):int(x2)]
                slice_name = f"{os.path.splitext(img_name)[0]}_s{i}_{j}"
                
                slice_labels = []
                for line in lines:
                    try:
                        cls_id = int(line[5])
                        if cls_id == 0 or cls_id == 11: continue 
                        
                        bx, by, bw, bh = float(line[0]), float(line[1]), float(line[2]), float(line[3])
                        
                        ix1, iy1 = max(x1, bx), max(y1, by)
                        ix2, iy2 = min(x2, bx + bw), min(y2, by + bh)
                        
                        iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
                        
                        if iw > 0 and ih > 0:
                            if (iw * ih) / (bw * bh + 1e-6) > IOB_THRESHOLD:
                                # Use the real slice size for border tiles.
                                rx_center = (ix1 + iw/2 - x1) / slice_w
                                ry_center = (iy1 + ih/2 - y1) / slice_h
                                rw = iw / slice_w
                                rh = ih / slice_h
                                # YOLO 类别通常从 0 开始，VisDrone 的 1-10 映射为 0-9
                                slice_labels.append(f"{cls_id-1} {rx_center:.6f} {ry_center:.6f} {rw:.6f} {rh:.6f}")
                    except (ValueError, IndexError):
                        continue

                if slice_labels:
                    cv2.imwrite(os.path.join(OUTPUT_IMG_DIR, f"{slice_name}.jpg"), slice_img)
                    with open(os.path.join(OUTPUT_LAB_DIR, f"{slice_name}.txt"), 'w') as f:
                        f.write('\n'.join(slice_labels))

    print("--- Slicing Success ---")

if __name__ == '__main__':
    slice_visdrone()
