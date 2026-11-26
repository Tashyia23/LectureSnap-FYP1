import os
import glob
import cv2
import csv
import numpy as np
from skimage.metrics import (
    structural_similarity,
    peak_signal_noise_ratio
)

datasets = {
    'kligler': 300,
    'jung': 87,
    'osr': 237,
    'docunet_docaligner': 130,
    'realdae': 145
}

all_results = []

for dataset, expected_count in datasets.items():

    dataset_dir = f'./data/eval/{dataset}'
    im_paths = sorted(
        glob.glob(os.path.join(dataset_dir, '*_in.*'))
    )

    psnr_values = []
    ssim_values = []
    failed = 0

    print(f"\n===== {dataset.upper()} =====")
    print(f"Expected images: {expected_count}")
    print(f"Input images found: {len(im_paths)}")

    for im_path in im_paths:

        pred_path = im_path.replace('_in.', '_docres.')
        gt_path = im_path.replace('_in.', '_gt.')

        pred = cv2.imread(pred_path)
        gt = cv2.imread(gt_path)

        if pred is None or gt is None:
            print(f"Missing/unreadable file: {im_path}")
            failed += 1
            continue

        if pred.shape != gt.shape:
            print(
                f"Shape mismatch: {os.path.basename(im_path)} "
                f"Pred={pred.shape}, GT={gt.shape}"
            )
            failed += 1
            continue

        try:
            ssim = structural_similarity(
                pred,
                gt,
                channel_axis=-1
            )

            psnr = peak_signal_noise_ratio(gt, pred)

            ssim_values.append(ssim)
            psnr_values.append(psnr)

            all_results.append({
                'dataset': dataset,
                'image': os.path.basename(im_path),
                'ssim': ssim,
                'psnr': psnr
            })

        except Exception as e:
            print(f"Error processing {im_path}: {e}")
            failed += 1

    if psnr_values:

        mean_ssim = np.mean(ssim_values)
        mean_psnr = np.mean(psnr_values)

        print(f"Successfully evaluated: {len(psnr_values)}")
        print(f"Failed: {failed}")
        print(f"Average SSIM: {mean_ssim:.6f}")
        print(f"Average PSNR: {mean_psnr:.6f} dB")

    else:
        mean_ssim = float('nan')
        mean_psnr = float('nan')
        print("No valid images evaluated.")

    print("--------------------------------")

# Save individual image results
with open('docres_metrics_per_image.csv', 'w', newline='') as f:

    writer = csv.DictWriter(
        f,
        fieldnames=['dataset', 'image', 'ssim', 'psnr']
    )

    writer.writeheader()
    writer.writerows(all_results)

# Save dataset-level averages
with open('docres_metrics_summary.csv', 'w', newline='') as f:

    writer = csv.writer(f)

    writer.writerow([
        'Dataset',
        'Evaluated Images',
        'Average SSIM',
        'Average PSNR (dB)'
    ])

    for dataset in datasets:

        rows = [
            r for r in all_results
            if r['dataset'] == dataset
        ]

        if rows:
            writer.writerow([
                dataset,
                len(rows),
                np.mean([r['ssim'] for r in rows]),
                np.mean([r['psnr'] for r in rows])
            ])

print("\n===== EVALUATION COMPLETE =====")
print(f"Total images evaluated: {len(all_results)}")
print("Saved: docres_metrics_per_image.csv")
print("Saved: docres_metrics_summary.csv")
