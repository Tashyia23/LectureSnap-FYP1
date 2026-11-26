import cv2
import glob
import os
import numpy as np

capture_dir = "datasets/LectureSnap/test/distorted_flat"
gt_dir = "datasets/LectureSnap/test/ground_truth_flat"

captures = sorted(glob.glob(os.path.join(capture_dir, "*.png")))

sift = cv2.SIFT_create(nfeatures=5000)
matcher = cv2.BFMatcher()

results = []

for i, capture_path in enumerate(captures, 1):
    name = os.path.basename(capture_path)
    gt_name = name.replace("_cap_", "_gth_")
    gt_path = os.path.join(gt_dir, gt_name)

    if not os.path.exists(gt_path):
        results.append((name, 0, 0, False))
        continue

    capture = cv2.imread(capture_path)
    gt = cv2.imread(gt_path)

    capture = cv2.resize(capture, (960, 720))
    gt = cv2.resize(gt, (960, 540))

    kp1, des1 = sift.detectAndCompute(
        cv2.cvtColor(capture, cv2.COLOR_BGR2GRAY), None)
    kp2, des2 = sift.detectAndCompute(
        cv2.cvtColor(gt, cv2.COLOR_BGR2GRAY), None)

    if des1 is None or des2 is None:
        results.append((name, 0, 0, False))
        continue

    pairs = matcher.knnMatch(des1, des2, k=2)
    good = [m for m, n in pairs if m.distance < 0.7 * n.distance]

    inliers = 0
    success = False

    if len(good) >= 4:
        src = np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
        dst = np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)

        H, mask = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)

        if H is not None:
            inliers = int(mask.sum())
            success = inliers >= 20 and inliers / len(good) >= 0.3

    results.append((name, len(good), inliers, success))

    if i % 25 == 0:
        print(f"Processed {i}/{len(captures)}")

successful = sum(r[3] for r in results)

print("\n========== REGISTRATION SUMMARY ==========")
print("Total pairs:", len(results))
print("Successful:", successful)
print("Failed:", len(results) - successful)
print("Success rate:", round(successful / max(len(results), 1) * 100, 2), "%")

with open("results/LectureSnap/registration_test.csv", "w") as f:
    f.write("filename,good_matches,inliers,success\n")
    for name, good, inliers, success in results:
        f.write(f"{name},{good},{inliers},{success}\n")

print("\nSaved: results/LectureSnap/registration_test.csv")
