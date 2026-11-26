import os
from PIL import Image

BASE = "results/LectureSnap"
GT_DIR = "datasets/LectureSnap/test/ground_truth_flat"
ORIGINAL_DIR = "datasets/LectureSnap/test/distorted_flat"

GROUPS = [
    ("Ground_Truth", GT_DIR, None),
    ("Original", ORIGINAL_DIR, None),
    ("Pretrained_GeoTr", f"{BASE}/full_geo", "_geo.png"),
    ("Pretrained_GeoTr_IllTr", f"{BASE}/full_ill", "_ill.png"),
    ("Finetuned_GeoTr", f"{BASE}/finetuned_geo", "_geo.png"),
    ("Finetuned_GeoTr_IllTr", f"{BASE}/finetuned_geo_ill", "_ill.png"),
]

with open(f"{BASE}/image_quality_all/common_subset.txt") as f:
    filenames = [line.strip() for line in f if line.strip()]

indices = [round(i * (len(filenames) - 1) / 4) for i in range(5)]
selected = [filenames[i] for i in indices]

os.makedirs("visual_samples", exist_ok=True)

for original_name in selected:
    gt_name = original_name.replace("_cap_", "_gth_")

    for label, folder, suffix in GROUPS:
        if label == "Ground_Truth":
            path = os.path.join(folder, gt_name)
        elif label == "Original":
            path = os.path.join(folder, original_name)
        else:
            path = os.path.join(folder, original_name.replace(".png", suffix))

        if not os.path.isfile(path):
            raise FileNotFoundError(path)

        img = Image.open(path).convert("RGB")
        output_name = f"{label}_{original_name}"
        img.save(os.path.join("visual_samples", output_name))

print("Selected five examples:")
for name in selected:
    print(name)

print("\nAll 30 images saved in visual_samples/")
