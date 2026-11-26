
import os
import sys
import csv
import glob
import argparse
import traceback

import cv2
import torch

import eval as docres_eval


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

DATASET_ROOT = "/home/juhi/projects/DocTr/datasets/LectureSnap/test"

INPUT_ROOT = os.path.join(DATASET_ROOT, "distorted")
GT_ROOT = os.path.join(DATASET_ROOT, "ground_truth")

OUTPUT_ROOT = "./experiment_results/stage2"

CATEGORIES = ["text_only", "image_only", "text_image"]

TASKS = [
    "dewarping",
    "deshadowing",
    "appearance",
    "deblurring",
    "binarization",
    "end2end",
]

CHECKPOINT = "./checkpoints/docres.pkl"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# --------------------------------------------------
# HELPER FUNCTIONS
# --------------------------------------------------

def get_pairs():
    pairs = []

    for category in CATEGORIES:
        input_dir = os.path.join(INPUT_ROOT, category)
        gt_dir = os.path.join(GT_ROOT, category)

        input_paths = sorted(
            glob.glob(os.path.join(input_dir, "*_cap_*.png"))
        )

        for input_path in input_paths:
            filename = os.path.basename(input_path)

            gt_filename = filename.replace("_cap_", "_gth_")
            gt_path = os.path.join(gt_dir, gt_filename)

            if not os.path.isfile(gt_path):
                print(f"[WARNING] Missing ground truth: {gt_filename}")
                continue

            pairs.append({
                "category": category,
                "input": input_path,
                "ground_truth": gt_path,
                "filename": filename,
            })

    return pairs


def save_manifest(rows, path):
    if not rows:
        return

    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def initialise_model():
    args = argparse.Namespace(model_path=CHECKPOINT)

    docres_eval.DEVICE = DEVICE

    model = docres_eval.model_init(args)

    return model


# --------------------------------------------------
# INFERENCE
# --------------------------------------------------

def run_task(model, pairs, task):

    task_dir = os.path.join(OUTPUT_ROOT, task)
    os.makedirs(task_dir, exist_ok=True)

    rows = []

    print(f"\n{'=' * 60}")
    print(f"Running task: {task}")
    print(f"{'=' * 60}")

    for item in pairs:

        category = item["category"]
        input_path = item["input"]
        gt_path = item["ground_truth"]

        filename = item["filename"]

        output_dir = os.path.join(task_dir, category)
        os.makedirs(output_dir, exist_ok=True)

        output_name = filename.replace("_cap_", "_pred_")
        output_path = os.path.join(output_dir, output_name)

        try:
            # Preserve original images; resize only for large-image tasks.
            inference_path = input_path
            temporary_input = None

            if task in ["deblurring", "binarization"]:
                original = cv2.imread(input_path)
                h, w = original.shape[:2]

                if max(h, w) > 1600:
                    scale = 1600 / max(h, w)
                    new_size = (round(w * scale), round(h * scale))
                    resized = cv2.resize(
                        original, new_size,
                        interpolation=cv2.INTER_AREA
                    )

                    temporary_input = os.path.join(
                        "/tmp",
                        f"docres_{task}_{os.getpid()}_{filename}"
                    )
                    cv2.imwrite(temporary_input, resized)
                    inference_path = temporary_input

            try:
                _, _, _, prediction = docres_eval.inference_one_im(
                    model,
                    inference_path,
                    task
                )
            finally:
                if temporary_input and os.path.exists(temporary_input):
                    os.remove(temporary_input)

            if prediction is None:
                raise ValueError("Model returned an empty prediction")

            if not cv2.imwrite(output_path, prediction):
                raise IOError("Failed to save prediction")

            rows.append({
                "task": task,
                "category": category,
                "input": input_path,
                "ground_truth": gt_path,
                "prediction": output_path,
                "status": "success",
                "error": "",
            })

        except Exception as e:

            rows.append({
                "task": task,
                "category": category,
                "input": input_path,
                "ground_truth": gt_path,
                "prediction": "",
                "status": "failed",
                "error": str(e),
            })

            print(f"\n[ERROR] {filename}: {e}")

        finally:
            # Restore FP32 before the next task.
            model.float()
            model.to(DEVICE)
            model.eval()

    manifest_path = os.path.join(task_dir, "manifest.csv")
    save_manifest(rows, manifest_path)

    successful = sum(r["status"] == "success" for r in rows)
    failed = len(rows) - successful

    print(f"\nTask completed: {task}")
    print(f"Successful: {successful}")
    print(f"Failed: {failed}")
    print(f"Manifest: {manifest_path}")

    return rows


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--limit",
        type=int,
        default=3,
        help="Number of image pairs to process; use 0 for all pairs"
    )
    args = parser.parse_args()

    os.makedirs(OUTPUT_ROOT, exist_ok=True)

    print("Device:", DEVICE)

    if DEVICE.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    print("\nCollecting LectureSnap test pairs...")

    pairs = get_pairs()

    category_counts = {}

    for category in CATEGORIES:
        category_counts[category] = sum(
            item["category"] == category for item in pairs
        )

    print("Total paired images:", len(pairs))

    if args.limit > 0:
        pairs = pairs[:args.limit]
        print(f"Pilot mode: processing {len(pairs)} image pairs")

    for category, count in category_counts.items():
        print(f"{category}: {count}")

    if not pairs:
        raise RuntimeError("No valid input-ground-truth pairs found")

    print("\nLoading original pretrained DocRes model...")

    model = initialise_model()

    print("Model loaded successfully.")

    all_rows = []

    for task in TASKS:

        rows = run_task(model, pairs, task)
        all_rows.extend(rows)

    combined_path = os.path.join(
        OUTPUT_ROOT,
        "stage2_inference_manifest.csv"
    )

    save_manifest(all_rows, combined_path)

    print("\n" + "=" * 60)
    print("STAGE 2 INFERENCE FINISHED")
    print("=" * 60)

    print("Total experiments:", len(TASKS))
    print("Total inference attempts:", len(all_rows))
    print("Successful:", sum(r["status"] == "success" for r in all_rows))
    print("Failed:", sum(r["status"] == "failed" for r in all_rows))

    print("\nCombined manifest:", combined_path)


if __name__ == "__main__":
    main()

