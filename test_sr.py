import os
import torch
import torchvision.transforms as T
from torchvision.utils import save_image
from PIL import Image
from models.edsr import EDSR  # 确保路径正确

def test_single_image(model, img_path, device, save_path):
    # 1. 读取并预处理
    img = Image.open(img_path).convert('RGB')
    transform = T.ToTensor()
    input_tensor = transform(img).unsqueeze(0).to(device)

    # 2. 推理
    with torch.no_grad():
        # 如果显存压力大，可以用 .half() 进一步压缩
        output = model(input_tensor)
        
    # 3. 后处理并保存
    # clamp 保证像素值在 [0, 1] 之间，防止颜色溢出
    save_image(output.clamp(0, 1), save_path)

def main():
    # --- 配置区域 ---
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    WEIGHTS_PATH = "./checkpoints/edsr_epoch20.pth" # 你的权重路径
    INPUT_DIR = r"E:\yolov11\Visdrone\SR_yolo\yolo\images"                    # 需要超分的图片目录
    OUTPUT_DIR = r"E:\yolov11\Visdrone\SR_yolo\yolo\SR_images"                   # 超分后的保存目录
    SCALE = 2
    
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # --- 加载模型 ---
    model = EDSR(n_resblocks=16, n_feats=64, scale=SCALE).to(DEVICE)
    
    # 加载权重 (处理可能存在的 OrderedDict key 不匹配问题)
    state_dict = torch.load(WEIGHTS_PATH, map_location=DEVICE)
    # 如果你之前保存的是整个 checkpoint 字典，用下面这行：
    # state_dict = state_dict['model_state_dict'] 
    model.load_state_dict(state_dict)
    model.eval() # 必须切换到推理模式

    print(f"正在使用 {DEVICE} 进行超分处理...")

    # --- 批量处理 ---
    img_list = [f for f in os.listdir(INPUT_DIR) if f.endswith(('.png', '.jpg'))]
    for img_name in img_list:
        input_path = os.path.join(INPUT_DIR, img_name)
        save_path = os.path.join(OUTPUT_DIR, img_name)
        
        test_single_image(model, input_path, DEVICE, save_path)
        print(f"已生成: {img_name}")

if __name__ == "__main__":
    main()
