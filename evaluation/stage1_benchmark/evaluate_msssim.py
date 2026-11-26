import csv
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from pytorch_msssim import ms_ssim

BASE = Path("datasets/DocUNet/ground_truth")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

MODELS = {
    "GeoTr": (
        Path("results/DocUNet/full_geo"),
        "_in_geo.png"
    ),
    "GeoTr + IllTr": (
        Path("results/DocUNet/full_ill"),
        "_in_ill.png"
    )
}

def load_image(path):
    img = Image.open(path).convert("L")
    arr = np.array(img, dtype=np.float32)
    return torch.from_numpy(arr).unsqueeze(0).unsqueeze(0).to(DEVICE)

ground_truth = {
    p.name.replace("_gt.png", ""): p
    for p in BASE.glob("*_gt.png")
}

all_results = []

for model_name, (output_dir, suffix) in MODELS.items():

    print(f"\nEvaluating {model_name}...")

    scores = []

    for key, gt_path in sorted(ground_truth.items()):
        pred_path = output_dir / f"{key}{suffix}"

        if not pred_path.exists():
            print("Missing:", pred_path)
            continue

        gt = load_image(gt_path)
        pred = load_image(pred_path)

        if gt.shape != pred.shape:
            print("Dimension mismatch:", key)
            continue

        if min(gt.shape[-2:]) <= 160:
            print("Image too small for MS-SSIM:", key)
            continue

        with torch.no_grad():
            score = ms_ssim(
                pred,
                gt,
                data_range=255,
                size_average=True
            ).item()

        scores.append((key, score))
        all_results.append((model_name, key, score))

    if scores:
        average = np.mean([s for _, s in scores])
        print(f"Evaluated: {len(scores)}/130")
        print(f"Average MS-SSIM: {average:.6f}")

    else:
        print("No valid images evaluated.")

with open("results/DocUNet/msssim_results.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["Model", "Image", "MS-SSIM"])
    writer.writerows(all_results)

print("\nSaved: results/DocUNet/msssim_results.csv")
print("Device:", DEVICE)
