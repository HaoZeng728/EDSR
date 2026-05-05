import os
import csv

import cv2
import matplotlib.pyplot as plt
import numpy as np
from skimage.metrics import structural_similarity as ssim


def load_and_resize(path, target_shape):
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(f"无法读取图像: {path}")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # 如果是 LR 图像，则用 Bicubic 放大到 HR 尺寸后再评估。
    if img.shape[:2] != target_shape:
        img = cv2.resize(img, (target_shape[1], target_shape[0]), interpolation=cv2.INTER_CUBIC)
    return img


def safe_psnr(img1, img2, data_range=255.0):
    diff = img1.astype(np.float64) - img2.astype(np.float64)
    mse = np.mean(diff * diff)
    if mse == 0:
        return float("inf")
    return 10.0 * np.log10((data_range ** 2) / mse)


def safe_ssim(img1, img2):
    return ssim(img1, img2, channel_axis=2, data_range=255)


def format_metric(value, digits=2):
    if np.isinf(value):
        return "inf"
    return f"{value:.{digits}f}"


def mean_without_inf(values):
    finite_values = [value for value in values if np.isfinite(value)]
    if not finite_values:
        return float("inf")
    return float(np.mean(finite_values))


def visualize_comparison(hr_img, lr_bicubic, sr_img, save_path, metrics):
    fig, axes = plt.subplots(1, 3, figsize=(20, 8))
    titles = ["Bicubic (Baseline)", "EDSR (Ours)", "Ground Truth (HR)"]
    imgs = [lr_bicubic, sr_img, hr_img]

    for ax, img, title in zip(axes, imgs, titles):
        ax.imshow(img)
        ax.set_title(title, fontsize=15)
        ax.axis("off")

    plt.figtext(
        0.2,
        0.1,
        f"PSNR: {format_metric(metrics['psnr_lr'])}\nSSIM: {format_metric(metrics['ssim_lr'], 4)}",
        ha="center",
        fontsize=12,
        color="red",
    )
    plt.figtext(
        0.5,
        0.1,
        f"PSNR: {format_metric(metrics['psnr_sr'])}\nSSIM: {format_metric(metrics['ssim_sr'], 4)}",
        ha="center",
        fontsize=12,
        color="green",
    )

    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()


def main():
    hr_dir = "data\\val_HR"
    lr_dir = "data\\val_LR"
    sr_dir = "data\\val_SR"
    result_dir = ".\\eval_results"
    metrics_csv_path = os.path.join(result_dir, "sr_metrics.csv")
    os.makedirs(result_dir, exist_ok=True)

    img_names = [f for f in os.listdir(sr_dir) if f.lower().endswith((".png", ".jpg", ".jpeg"))]

    avg_psnr_lr, avg_ssim_lr = [], []
    avg_psnr_sr, avg_ssim_sr = [], []
    metrics_rows = []

    print(f"开始评估 {len(img_names)} 张图像...")

    for name in img_names:
        hr_path = os.path.join(hr_dir, name)
        hr = cv2.imread(hr_path)
        if hr is None:
            print(f"跳过，HR 图像无法读取: {hr_path}")
            continue

        hr = cv2.cvtColor(hr, cv2.COLOR_BGR2RGB)
        h, w = hr.shape[:2]

        try:
            sr = load_and_resize(os.path.join(sr_dir, name), (h, w))
            lr_bicubic = load_and_resize(os.path.join(lr_dir, name), (h, w))
        except FileNotFoundError as exc:
            print(f"跳过，{exc}")
            continue

        p_lr = safe_psnr(hr, lr_bicubic)
        s_lr = safe_ssim(hr, lr_bicubic)
        p_sr = safe_psnr(hr, sr)
        s_sr = safe_ssim(hr, sr)

        avg_psnr_lr.append(p_lr)
        avg_ssim_lr.append(s_lr)
        avg_psnr_sr.append(p_sr)
        avg_ssim_sr.append(s_sr)
        metrics_rows.append(
            {
                "image_name": name,
                "psnr_bicubic": format_metric(p_lr),
                "ssim_bicubic": format_metric(s_lr, 4),
                "psnr_sr": format_metric(p_sr),
                "ssim_sr": format_metric(s_sr, 4),
            }
        )

        if len(avg_psnr_sr) <= 5:
            metrics = {
                "psnr_lr": p_lr,
                "ssim_lr": s_lr,
                "psnr_sr": p_sr,
                "ssim_sr": s_sr,
            }
            visualize_comparison(hr, lr_bicubic, sr, os.path.join(result_dir, f"cmp_{name}"), metrics)

    if not avg_psnr_sr:
        print("没有成功评估任何图像，请检查 HR/LR/SR 目录和文件名是否一致。")
        return

    mean_psnr_lr = mean_without_inf(avg_psnr_lr)
    mean_ssim_lr = float(np.mean(avg_ssim_lr))
    mean_psnr_sr = mean_without_inf(avg_psnr_sr)
    mean_ssim_sr = float(np.mean(avg_ssim_sr))
    inf_psnr_lr_count = sum(1 for value in avg_psnr_lr if np.isinf(value))
    inf_psnr_sr_count = sum(1 for value in avg_psnr_sr if np.isinf(value))

    print("\n" + "=" * 30)
    print("最终评估报告 (Mean Metrics)")
    print(
        f"Bicubic Interpolation: PSNR = {format_metric(mean_psnr_lr)}, "
        f"SSIM = {format_metric(mean_ssim_lr, 4)}"
    )
    print(
        f"EDSR Reconstruction:   PSNR = {format_metric(mean_psnr_sr)}, "
        f"SSIM = {format_metric(mean_ssim_sr, 4)}"
    )
    print(f"Bicubic PSNR = inf 样本数: {inf_psnr_lr_count}")
    print(f"EDSR PSNR = inf 样本数: {inf_psnr_sr_count}")
    print("=" * 30)

    metrics_rows.append(
        {
            "image_name": "MEAN",
            "psnr_bicubic": format_metric(mean_psnr_lr),
            "ssim_bicubic": format_metric(mean_ssim_lr, 4),
            "psnr_sr": format_metric(mean_psnr_sr),
            "ssim_sr": format_metric(mean_ssim_sr, 4),
        }
    )
    metrics_rows.append(
        {
            "image_name": "INF_COUNT",
            "psnr_bicubic": str(inf_psnr_lr_count),
            "ssim_bicubic": "",
            "psnr_sr": str(inf_psnr_sr_count),
            "ssim_sr": "",
        }
    )

    with open(metrics_csv_path, "w", newline="", encoding="utf-8-sig") as csv_file:
        writer = csv.DictWriter(
            csv_file,
            fieldnames=["image_name", "psnr_bicubic", "ssim_bicubic", "psnr_sr", "ssim_sr"],
        )
        writer.writeheader()
        writer.writerows(metrics_rows)

    print(f"指标已保存到: {metrics_csv_path}")


if __name__ == "__main__":
    main()
