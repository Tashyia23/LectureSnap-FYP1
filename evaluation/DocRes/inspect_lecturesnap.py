import cv2
import glob
import os

root = "/home/juhi/projects/DocTr/datasets/LectureSnap/test"

for category in ["text_only", "image_only", "text_image"]:
    input_dir = os.path.join(root, "distorted", category)
    gt_dir = os.path.join(root, "ground_truth", category)

    print(f"\n{'='*50}")
    print(category.upper())
    print(f"{'='*50}")

    files = sorted(glob.glob(
        os.path.join(input_dir, "*_cap_*.png")
    ))

    for path in files[:5]:
        filename = os.path.basename(path)
        gt_name = filename.replace("_cap_", "_gth_")

        inp = cv2.imread(path)
        gt = cv2.imread(os.path.join(gt_dir, gt_name))

        if inp is None or gt is None:
            continue

        ih, iw = inp.shape[:2]
        gh, gw = gt.shape[:2]

        print(f"\n{filename}")
        print(f"Input: {iw}x{ih} | Ratio: {iw/ih:.3f}")
        print(f"GT:    {gw}x{gh} | Ratio: {gw/gh:.3f}")
