import os
import csv
import cv2
import numpy as np
import torch
from types import SimpleNamespace
from skimage.metrics import structural_similarity, peak_signal_noise_ratio

import eval as docres_eval

MANIFEST = "/home/juhi/datasets/LectureSnap/lecturesnap_manifest.csv"
ORIGINAL = "/home/juhi/projects/DocRes/checkpoints/docres.pkl"
FINETUNED = "/home/juhi/projects/DocRes/checkpoints/lecturesnap_appearance_full/best_checkpoint.pth"

OUTPUT = "/home/juhi/projects/DocRes/experiment_results/stage3_appearance_comparison"
os.makedirs(OUTPUT, exist_ok=True)

if not torch.cuda.is_available():
    raise RuntimeError("CUDA is not available.")

device = torch.device("cuda:0")
torch.cuda.set_device(0)
docres_eval.DEVICE = device

# Load untouched test manifest
with open(MANIFEST, newline="") as f:
    records = [r for r in csv.DictReader(f) if r["split"] == "test"]

if len(records) != 225:
    raise RuntimeError(f"Expected 225 test pairs, found {len(records)}")

print("Test pairs:", len(records))
print("GPU:", torch.cuda.get_device_name(0))

models = [
    ("pretrained", ORIGINAL),
    ("finetuned", FINETUNED)
]

all_results = []

for model_name, checkpoint_path in models:
    if not os.path.isfile(checkpoint_path):
        raise FileNotFoundError(checkpoint_path)

    print(f"\n===== EVALUATING {model_name.upper()} =====")
    print("Checkpoint:", checkpoint_path)

    if model_name == "pretrained":
        # Original checkpoint uses DDP-prefixed parameter names.
        model = docres_eval.model_init(
            SimpleNamespace(model_path=checkpoint_path)
        )
    else:
        # Fine-tuned checkpoint was saved without the DDP "module." prefix.
        model = docres_eval.restormer_arch.Restormer(
            inp_channels=6,
            out_channels=3,
            dim=48,
            num_blocks=[2, 3, 3, 4],
            num_refinement_blocks=4,
            heads=[1, 2, 4, 8],
            ffn_expansion_factor=2.66,
            bias=False,
            LayerNorm_type="WithBias",
            dual_pixel_task=True
        )

        finetuned_state = torch.load(
            checkpoint_path, map_location="cpu"
        )["model_state"]

        model.load_state_dict(finetuned_state, strict=True)
        model = model.to(device).eval()
        print("Fine-tuned weights loaded directly.")

    prediction_dir = os.path.join(OUTPUT, model_name, "predictions")
    os.makedirs(prediction_dir, exist_ok=True)

    image_results = []

    for i, row in enumerate(records, 1):
        input_path = row["input_path"]
        gt_path = row["gt_path"]

        image = cv2.imread(input_path)
        gt = cv2.imread(gt_path)

        if image is None or gt is None:
            print(f"Skipping unreadable pair {i}: {input_path}")
            continue

        try:
            _, _, _, prediction = docres_eval.appearance(model, input_path)

            if prediction is None:
                raise RuntimeError("Model returned no prediction")

            filename = os.path.basename(input_path)
            output_path = os.path.join(prediction_dir, filename)

            if not cv2.imwrite(output_path, prediction):
                raise RuntimeError("Could not save prediction")

            # Preliminary comparison: resize GT to prediction dimensions.
            # This does NOT geometrically register the images.
            gt_resized = cv2.resize(
                gt,
                (prediction.shape[1], prediction.shape[0]),
                interpolation=cv2.INTER_AREA
            )

            ssim_value = structural_similarity(
                gt_resized,
                prediction,
                channel_axis=-1,
                data_range=255
            )

            psnr_value = peak_signal_noise_ratio(
                gt_resized,
                prediction,
                data_range=255
            )

            result = {
                "model": model_name,
                "category": row["category"],
                "input_path": input_path,
                "gt_path": gt_path,
                "prediction_path": output_path,
                "ssim": float(ssim_value),
                "psnr": float(psnr_value)
            }

            image_results.append(result)
            all_results.append(result)

        except Exception as e:
            print(f"Error on image {i}: {filename if 'filename' in locals() else input_path}")
            print(str(e))

        if i % 25 == 0:
            print(f"Processed {i}/{len(records)}")

    del model
    torch.cuda.empty_cache()

    if not image_results:
        raise RuntimeError(f"No successful predictions for {model_name}")

    print(f"\n{model_name}: {len(image_results)} predictions")
    print("Mean SSIM:", np.mean([r["ssim"] for r in image_results]))
    print("Mean PSNR:", np.mean([r["psnr"] for r in image_results]))

# Save per-image metrics
per_image_path = os.path.join(OUTPUT, "per_image_metrics.csv")

with open(per_image_path, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(all_results[0].keys()))
    writer.writeheader()
    writer.writerows(all_results)

# Save summary
summary_path = os.path.join(OUTPUT, "summary_metrics.csv")

with open(summary_path, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["model", "successful_images", "mean_ssim", "mean_psnr"])

    for name in ["pretrained", "finetuned"]:
        subset = [r for r in all_results if r["model"] == name]
        if subset:
            writer.writerow([
                name,
                len(subset),
                np.mean([r["ssim"] for r in subset]),
                np.mean([r["psnr"] for r in subset])
            ])

print("\n===== EVALUATION COMPLETED =====")
print("Per-image results:", per_image_path)
print("Summary:", summary_path)
print("Predictions:", OUTPUT)
