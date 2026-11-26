import os
import glob
import csv
import cv2
import numpy as np
import torch
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
from pytorch_msssim import ms_ssim

GT_DIR = "datasets/LectureSnap/test/ground_truth_flat"

GROUPS = {
    "Original": ("datasets/LectureSnap/test/distorted_flat", None),
    "GeoTr": ("results/LectureSnap/full_geo", "_geo.png"),
    "GeoTr + IllTr": ("results/LectureSnap/full_ill", "_ill.png"),
    "Fine-tuned GeoTr": ("results/LectureSnap/finetuned_geo", "_geo.png"),
    "Fine-tuned GeoTr + IllTr": (
        "results/LectureSnap/finetuned_geo_ill", "_ill.png"
    ),
}

OUTPUT_DIR = "results/LectureSnap/image_quality_all"
os.makedirs(OUTPUT_DIR, exist_ok=True)

SIZE = (960, 540)
sift = cv2.SIFT_create(nfeatures=5000)
matcher = cv2.BFMatcher()


def largest_valid_rectangle(mask):
    heights = np.zeros(mask.shape[1], dtype=int)
    best_area = 0
    best_rect = None

    for y in range(mask.shape[0]):
        heights = np.where(mask[y] > 0, heights + 1, 0)
        stack = []

        for x in range(len(heights) + 1):
            h = heights[x] if x < len(heights) else 0
            start = x

            while stack and stack[-1][1] > h:
                index, height = stack.pop()
                area = height * (x - index)

                if area > best_area:
                    best_area = area
                    best_rect = (index, y - height + 1, x - index, height)

                start = index

            stack.append((start, h))

    return best_rect


def register_and_measure(image_path, gt_path):
    image = cv2.imread(image_path)
    gt = cv2.imread(gt_path)

    if image is None or gt is None:
        return None

    image = cv2.resize(image, SIZE)
    gt = cv2.resize(gt, SIZE)

    gray1 = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray2 = cv2.cvtColor(gt, cv2.COLOR_BGR2GRAY)

    kp1, des1 = sift.detectAndCompute(gray1, None)
    kp2, des2 = sift.detectAndCompute(gray2, None)

    if des1 is None or des2 is None:
        return None

    pairs = matcher.knnMatch(des1, des2, k=2)
    good = [m for m, n in pairs if m.distance < 0.7 * n.distance]

    if len(good) < 4:
        return None

    src = np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst = np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)

    H, inlier_mask = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)

    if H is None or inlier_mask is None:
        return None

    inliers = int(inlier_mask.sum())

    if inliers < 20 or inliers / len(good) < 0.3:
        return None

    warped = cv2.warpPerspective(image, H, SIZE)

    source_mask = np.ones(image.shape[:2], dtype=np.uint8) * 255
    valid_mask = cv2.warpPerspective(source_mask, H, SIZE)
    valid_mask = cv2.erode(valid_mask, np.ones((3, 3), np.uint8))

    rect = largest_valid_rectangle(valid_mask)

    if rect is None:
        return None

    x, y, w, h = rect

    if w < 160 or h < 160:
        return None

    pred = cv2.cvtColor(warped[y:y+h, x:x+w], cv2.COLOR_BGR2RGB)
    target = cv2.cvtColor(gt[y:y+h, x:x+w], cv2.COLOR_BGR2RGB)

    pred = pred.astype(np.float32) / 255.0
    target = target.astype(np.float32) / 255.0

    psnr = peak_signal_noise_ratio(target, pred, data_range=1.0)
    ssim = structural_similarity(
        target, pred, data_range=1.0, channel_axis=2
    )

    pred_tensor = torch.from_numpy(
        np.transpose(pred, (2, 0, 1))[None, ...]
    )
    target_tensor = torch.from_numpy(
        np.transpose(target, (2, 0, 1))[None, ...]
    )

    with torch.no_grad():
        msssim = ms_ssim(
            pred_tensor, target_tensor,
            data_range=1.0, size_average=True
        ).item()

    return {
        "PSNR": psnr,
        "SSIM": ssim,
        "MS_SSIM": msssim,
        "Inliers": inliers,
        "Crop_width": w,
        "Crop_height": h
    }


originals = sorted(glob.glob(os.path.join(GROUPS["Original"][0], "*.png")))
if not originals:
    raise RuntimeError("No original test images found.")

# Verify all expected files before starting the expensive evaluation.
for group, (folder, suffix) in GROUPS.items():
    missing = []

    for original_path in originals:
        name = os.path.basename(original_path)
        gt_name = name.replace("_cap_", "_gth_")
        gt_path = os.path.join(GT_DIR, gt_name)

        if suffix is None:
            image_path = original_path
        else:
            image_path = os.path.join(
                folder, name.replace(".png", suffix)
            )

        if not os.path.isfile(image_path) or not os.path.isfile(gt_path):
            missing.append(name)

    print(f"{group}: {len(originals) - len(missing)}/{len(originals)} files ready")

    if missing:
        raise RuntimeError(
            f"{group}: {len(missing)} missing files. "
            f"First missing original: {missing[0]}"
        )

individual = []
success_by_group = {}

for group, (folder, suffix) in GROUPS.items():
    print(f"\nEvaluating {group}...")
    success_by_group[group] = {}
    successful = 0

    for i, original_path in enumerate(originals, 1):
        name = os.path.basename(original_path)
        gt_name = name.replace("_cap_", "_gth_")
        gt_path = os.path.join(GT_DIR, gt_name)

        if suffix is None:
            image_path = original_path
        else:
            image_path = os.path.join(folder, name.replace(".png", suffix))

        result = register_and_measure(image_path, gt_path)

        success_by_group[group][name] = result is not None

        if result is not None:
            individual.append({
                "Group": group,
                "Filename": name,
                **result
            })
            successful += 1

        if i % 25 == 0:
            print(f"Processed {i}/{len(originals)}")

    print(f"Successful registrations: {successful}/{len(originals)}")

# Individual method summaries (each method's successful cases).
summary_individual = []

for group in GROUPS:
    rows = [r for r in individual if r["Group"] == group]

    for metric in ["PSNR", "SSIM", "MS_SSIM"]:
        values = [r[metric] for r in rows]

        if values:
            summary_individual.append({
                "Group": group,
                "Metric": metric,
                "Count": len(values),
                "Mean": float(np.mean(values)),
                "Std": float(np.std(values))
            })

# Common subset: images successfully registered for all five methods.
common_names = [
    os.path.basename(path) for path in originals
    if all(success_by_group[group].get(os.path.basename(path), False)
           for group in GROUPS)
]

with open(os.path.join(OUTPUT_DIR, "common_subset.txt"), "w") as f:
    f.write("\n".join(common_names) + ("\n" if common_names else ""))

summary_common = []

for group in GROUPS:
    rows = [
        r for r in individual
        if r["Group"] == group and r["Filename"] in set(common_names)
    ]

    for metric in ["PSNR", "SSIM", "MS_SSIM"]:
        values = [r[metric] for r in rows]

        if values:
            summary_common.append({
                "Group": group,
                "Metric": metric,
                "Count": len(values),
                "Mean": float(np.mean(values)),
                "Std": float(np.std(values))
            })

def save_csv(filename, rows, fields):
    with open(os.path.join(OUTPUT_DIR, filename), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


save_csv(
    "individual_metrics.csv",
    individual,
    ["Group", "Filename", "PSNR", "SSIM", "MS_SSIM",
     "Inliers", "Crop_width", "Crop_height"]
)

save_csv(
    "summary_individual.csv",
    summary_individual,
    ["Group", "Metric", "Count", "Mean", "Std"]
)

save_csv(
    "summary_common_subset.csv",
    summary_common,
    ["Group", "Metric", "Count", "Mean", "Std"]
)

print("\n========== INDIVIDUAL METHOD RESULTS ==========")
for row in summary_individual:
    print(
        f"{row['Group']:25} | {row['Metric']:8} | "
        f"N={row['Count']:3} | Mean={row['Mean']:.6f} | "
        f"Std={row['Std']:.6f}"
    )

print(f"\n========== FIVE-METHOD COMMON SUBSET: N={len(common_names)} ==========")
for row in summary_common:
    print(
        f"{row['Group']:25} | {row['Metric']:8} | "
        f"N={row['Count']:3} | Mean={row['Mean']:.6f} | "
        f"Std={row['Std']:.6f}"
    )

print("\nSaved results in:", OUTPUT_DIR)
