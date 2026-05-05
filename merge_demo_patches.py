import os
import re
from collections import defaultdict

import cv2
import numpy as np
from tqdm import tqdm


BASE_DIR = os.path.join(".", "data", "demo_data")
INPUT_DIRS = {
    "HR": os.path.join(BASE_DIR, "HR"),
    "SR": os.path.join(BASE_DIR, "SR"),
    "LR": os.path.join(BASE_DIR, "LR"),
}
OUTPUT_DIRS = {
    "HR": os.path.join(BASE_DIR, "merged_HR"),
    "SR": os.path.join(BASE_DIR, "merged_SR"),
    "LR": os.path.join(BASE_DIR, "merged_LR"),
}

PATCH_PATTERN = re.compile(r"^(?P<base>.+)_p(?P<idx>\d+)\.(png|jpg|jpeg)$", re.IGNORECASE)
GRID_SIZE = 4


def collect_groups(folder):
    groups = defaultdict(list)
    for name in os.listdir(folder):
        match = PATCH_PATTERN.match(name)
        if not match:
            continue
        groups[match.group("base")].append((int(match.group("idx")), name))
    return groups


def merge_group(folder, patch_files, save_path):
    patch_files = sorted(patch_files, key=lambda item: item[0])
    first_patch = cv2.imread(os.path.join(folder, patch_files[0][1]))
    if first_patch is None:
        raise ValueError(f"Failed to read patch: {patch_files[0][1]}")

    patch_h, patch_w = first_patch.shape[:2]
    channels = first_patch.shape[2]
    expected_count = GRID_SIZE * GRID_SIZE
    if len(patch_files) != expected_count:
        raise ValueError(
            f"Expected {expected_count} patches, got {len(patch_files)} for {os.path.basename(save_path)}"
        )

    merged = np.zeros((patch_h * GRID_SIZE, patch_w * GRID_SIZE, channels), dtype=np.uint8)

    for idx, filename in patch_files:
        patch = cv2.imread(os.path.join(folder, filename))
        if patch is None:
            raise ValueError(f"Failed to read patch: {filename}")
        row, col = divmod(idx, GRID_SIZE)
        y0 = row * patch_h
        x0 = col * patch_w
        merged[y0:y0 + patch_h, x0:x0 + patch_w] = patch

    cv2.imwrite(save_path, merged)


def main():
    for output_dir in OUTPUT_DIRS.values():
        os.makedirs(output_dir, exist_ok=True)

    hr_groups = collect_groups(INPUT_DIRS["HR"])
    sr_groups = collect_groups(INPUT_DIRS["SR"])
    lr_groups = collect_groups(INPUT_DIRS["LR"])

    common_bases = sorted(set(hr_groups) & set(sr_groups) & set(lr_groups))
    print(f"Found {len(common_bases)} matched image groups.")

    skipped_bases = []
    for base_name in tqdm(common_bases, desc="Merging demo patches"):
        hr_count = len(hr_groups[base_name])
        sr_count = len(sr_groups[base_name])
        lr_count = len(lr_groups[base_name])
        expected_count = GRID_SIZE * GRID_SIZE

        if hr_count != expected_count or sr_count != expected_count or lr_count != expected_count:
            skipped_bases.append((base_name, hr_count, sr_count, lr_count))
            continue

        merge_group(INPUT_DIRS["HR"], hr_groups[base_name], os.path.join(OUTPUT_DIRS["HR"], f"{base_name}.png"))
        merge_group(INPUT_DIRS["SR"], sr_groups[base_name], os.path.join(OUTPUT_DIRS["SR"], f"{base_name}.png"))
        merge_group(INPUT_DIRS["LR"], lr_groups[base_name], os.path.join(OUTPUT_DIRS["LR"], f"{base_name}.png"))

    print("Done.")
    print(f"HR output: {os.path.abspath(OUTPUT_DIRS['HR'])}")
    print(f"SR output: {os.path.abspath(OUTPUT_DIRS['SR'])}")
    print(f"LR output: {os.path.abspath(OUTPUT_DIRS['LR'])}")
    if skipped_bases:
        print(f"Skipped {len(skipped_bases)} incomplete groups:")
        for base_name, hr_count, sr_count, lr_count in skipped_bases:
            print(f"  {base_name}: HR={hr_count}, SR={sr_count}, LR={lr_count}")


if __name__ == "__main__":
    main()
