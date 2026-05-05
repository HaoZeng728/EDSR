import argparse
import math
import random
import shutil
from pathlib import Path


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Randomly split an image + YOLO label dataset into SR and YOLO subsets. "
            "The SR subset gets 40%% by default and the YOLO subset gets the rest."
        )
    )
    parser.add_argument("--images-dir", required=True, help="Source image directory.")
    parser.add_argument("--labels-dir", required=True, help="Source YOLO label directory.")
    parser.add_argument(
        "--output-dir",
        required=True,
        help="Output root directory. It will contain sr/ and yolo/ subdirectories.",
    )
    parser.add_argument(
        "--sr-ratio",
        type=float,
        default=0.4,
        help="Ratio of samples assigned to the SR subset. Default: 0.4",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducible splits. Default: 42",
    )
    parser.add_argument(
        "--copy-missing-label-images",
        action="store_true",
        help="Also copy images even when the corresponding .txt label file is missing.",
    )
    return parser.parse_args()


def collect_samples(images_dir: Path, labels_dir: Path):
    samples = []
    missing_labels = []

    for image_path in sorted(images_dir.iterdir()):
        if not image_path.is_file() or image_path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue

        label_path = labels_dir / f"{image_path.stem}.txt"
        if label_path.exists():
            samples.append((image_path, label_path))
        else:
            missing_labels.append(image_path)

    return samples, missing_labels


def ensure_output_dirs(output_root: Path, subset_name: str):
    subset_root = output_root / subset_name
    image_dir = subset_root / "images"
    label_dir = subset_root / "labels"
    image_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)
    return image_dir, label_dir


def copy_classes_file(labels_dir: Path, target_label_dirs):
    classes_path = labels_dir / "classes.txt"
    if not classes_path.exists():
        raise FileNotFoundError(f"classes.txt not found: {classes_path}")

    for target_dir in target_label_dirs:
        shutil.copy2(classes_path, target_dir / "classes.txt")


def copy_subset(samples, image_target_dir: Path, label_target_dir: Path):
    for image_path, label_path in samples:
        shutil.copy2(image_path, image_target_dir / image_path.name)
        shutil.copy2(label_path, label_target_dir / label_path.name)


def copy_images_without_labels(image_paths, image_target_dir: Path):
    for image_path in image_paths:
        shutil.copy2(image_path, image_target_dir / image_path.name)


def main():
    args = parse_args()

    images_dir = Path(args.images_dir).resolve()
    labels_dir = Path(args.labels_dir).resolve()
    output_dir = Path(args.output_dir).resolve()

    if not images_dir.is_dir():
        raise NotADirectoryError(f"Image directory not found: {images_dir}")
    if not labels_dir.is_dir():
        raise NotADirectoryError(f"Label directory not found: {labels_dir}")
    if not 0 < args.sr_ratio < 1:
        raise ValueError("--sr-ratio must be between 0 and 1.")

    samples, missing_labels = collect_samples(images_dir, labels_dir)
    if not samples:
        raise RuntimeError("No valid image-label pairs were found.")

    rng = random.Random(args.seed)
    rng.shuffle(samples)

    sr_count = math.floor(len(samples) * args.sr_ratio)
    sr_samples = samples[:sr_count]
    yolo_samples = samples[sr_count:]

    sr_image_dir, sr_label_dir = ensure_output_dirs(output_dir, "sr")
    yolo_image_dir, yolo_label_dir = ensure_output_dirs(output_dir, "yolo")

    copy_subset(sr_samples, sr_image_dir, sr_label_dir)
    copy_subset(yolo_samples, yolo_image_dir, yolo_label_dir)
    copy_classes_file(labels_dir, [sr_label_dir, yolo_label_dir])

    if missing_labels and args.copy_missing_label_images:
        split_index = math.floor(len(missing_labels) * args.sr_ratio)
        rng.shuffle(missing_labels)
        copy_images_without_labels(missing_labels[:split_index], sr_image_dir)
        copy_images_without_labels(missing_labels[split_index:], yolo_image_dir)

    print(f"Total valid pairs: {len(samples)}")
    print(f"SR pairs: {len(sr_samples)}")
    print(f"YOLO pairs: {len(yolo_samples)}")
    print(f"SR output: {sr_image_dir.parent}")
    print(f"YOLO output: {yolo_image_dir.parent}")

    if missing_labels:
        print(f"Images without labels: {len(missing_labels)}")
        if args.copy_missing_label_images:
            print("Missing-label images were copied by the same ratio.")
        else:
            print("Missing-label images were skipped.")


if __name__ == "__main__":
    main()
