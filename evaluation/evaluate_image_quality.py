import os
import glob
import csv
import cv2
import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
from pytorch_msssim import ms_ssim

# --------------------------------------------------
# Paths and settings
# --------------------------------------------------
GT_DIR = "datasets/LectureSnap/test/ground_truth_flat"

GROUPS = {
    "Original": "datasets/LectureSnap/test/distorted_flat",
    "GeoTr": "results/LectureSnap/full_geo",
    "GeoTr + IllTr": "results/LectureSnap/full_ill"
}

OUTPUT_DIR = "results/LectureSnap/image_quality"
os.makedirs(OUTPUT_DIR, exist_ok=True)

SIZE = (960, 540)
sift = cv2.SIFT_create(nfeatures=5000)
matcher = cv2.BFMatcher()

# Find largest rectangle containing only valid pixels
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

    if H is None:
        return None

    inliers = int(inlier_mask.sum())

    if inliers < 20 or inliers / len(good) < 0.3:
        return None

    warped = cv2.warpPerspective(image, H, SIZE)

    source_mask = np.ones(image.shape[:2], dtype=np.uint8) * 255
    valid_mask = cv2.warpPerspective(source_mask, H, SIZE)

    # Erode slightly to avoid interpolation boundary pixels
    valid_mask = cv2.erode(valid_mask, np.ones((3, 3), np.uint8))

    rect = largest_valid_rectangle(valid_mask)

    if rect is None:
        return None

    x, y, w, h = rect

    if w < 160 or h < 160:
        return None

    # Convert BGR to RGB and normalize
    pred = cv2.cvtColor(warped[y:y+h, x:x+w], cv2.COLOR_BGR2RGB)
    target = cv2.cvtColor(gt[y:y+h, x:x+w], cv2.COLOR_BGR2RGB)

    pred = pred.astype(np.float32) / 255.0
    target = target.astype(np.float32) / 255.0

    psnr = peak_signal_noise_ratio(target, pred, data_range=1.0)

    ssim = structural_similarity(
        target, pred, data_range=1.0, channel_axis=2
    )

    # MS-SSIM requires sufficiently large images
    pred_tensor = np.transpose(pred, (2, 0, 1))[None, ...]
    target_tensor = np.transpose(target, (2, 0, 1))[None, ...]

    import torch
    with torch.no_grad():
        pred_tensor = torch.from_numpy(pred_tensor)
        target_tensor = torch.from_numpy(target_tensor)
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

# --------------------------------------------------
# Evaluate all groups
# --------------------------------------------------
individual = []
summary = []

originals = sorted(glob.glob(os.path.join(GROUPS["Original"], "*.png")))

for group, folder in GROUPS.items():
    print(f"\nEvaluating {group}...")

    group_results = []

    for i, original_path in enumerate(originals, 1):
        original_name = os.path.basename(original_path)
        gt_name = original_name.replace("_cap_", "_gth_")
        gt_path = os.path.join(GT_DIR, gt_name)

        if group == "Original":
            image_path = original_path
        elif group == "GeoTr":
            image_path = os.path.join(
                folder, original_name.replace(".png", "_geo.png")
            )
        else:
            image_path = os.path.join(
                folder, original_name.replace(".png", "_ill.png")
            )

        if not os.path.exists(image_path) or not os.path.exists(gt_path):
            continue

        result = register_and_measure(image_path, gt_path)

        if result is not None:
            row = {
                "Group": group,
                "Filename": original_name,
                **result
            }
            individual.append(row)
            group_results.append(result)

        if i % 25 == 0:
            print(f"Processed {i}/{len(originals)}")

    print(f"Successful evaluations: {len(group_results)}/{len(originals)}")

    if group_results:
        for metric in ["PSNR", "SSIM", "MS_SSIM"]:
            values = [r[metric] for r in group_results]
            summary.append({
                "Group": group,
                "Metric": metric,
                "Count": len(values),
                "Mean": float(np.mean(values)),
                "Std": float(np.std(values))
            })

# --------------------------------------------------
# Save results
# --------------------------------------------------
with open(os.path.join(OUTPUT_DIR, "individual_metrics.csv"), "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=[
        "Group", "Filename", "PSNR", "SSIM", "MS_SSIM",
        "Inliers", "Crop_width", "Crop_height"
    ])
    writer.writeheader()
    writer.writerows(individual)

with open(os.path.join(OUTPUT_DIR, "summary_metrics.csv"), "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=[
        "Group", "Metric", "Count", "Mean", "Std"
    ])
    writer.writeheader()
    writer.writerows(summary)

print("\n========== FINAL IMAGE QUALITY RESULTS ==========")
for row in summary:
    print(
        f"{row['Group']:15} | {row['Metric']:8} | "
        f"N={row['Count']:3} | Mean={row['Mean']:.6f} | "
        f"Std={row['Std']:.6f}"
    )

print("\nSaved:")
print(os.path.join(OUTPUT_DIR, "individual_metrics.csv"))
print(os.path.join(OUTPUT_DIR, "summary_metrics.csv"))
