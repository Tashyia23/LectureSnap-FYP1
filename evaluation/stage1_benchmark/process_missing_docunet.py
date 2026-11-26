import os
import glob
import torch
import cv2
import eval as docres_eval

# Use GPU 0
docres_eval.DEVICE = torch.device(
    'cuda:0' if torch.cuda.is_available() else 'cpu'
)

# Dataset configuration
dataset = 'docunet_docaligner'
task = 'appearance'
dataset_dir = f'./data/eval/{dataset}'

# Initialise the original DocRes model
print("Initialising DocRes...")
args = type('Args', (), {
    'model_path': './checkpoints/docres.pkl'
})()

model = docres_eval.model_init(args)

# Find input images
im_paths = sorted(glob.glob(os.path.join(dataset_dir, '*_in.*')))

processed = 0
skipped = 0
failed = 0

print(f"\nProcessing dataset: {dataset}")
print(f"Total input images: {len(im_paths)}")

for im_path in im_paths:

    pred_path = im_path.replace('_in.', '_docres.')

    # Preserve existing predictions
    if os.path.exists(pred_path):
        skipped += 1
        continue

    try:
        _, _, _, restored = docres_eval.inference_one_im(
            model, im_path, task
        )

        if restored is None:
            raise ValueError("Model returned an empty result")

        if not cv2.imwrite(pred_path, restored):
            raise IOError("Could not save prediction")

        processed += 1
        print(f"[{processed}] Saved: {os.path.basename(pred_path)}")

    except Exception as e:
        failed += 1
        print(f"FAILED: {os.path.basename(im_path)}")
        print(f"Reason: {e}")

print("\n===== SUMMARY =====")
print(f"New predictions: {processed}")
print(f"Existing predictions skipped: {skipped}")
print(f"Failed images: {failed}")
