from pathlib import Path
from PIL import Image
import pytesseract
import re
import unicodedata
import csv

BASE = Path("datasets/LectureSnap/test")
RESULTS = Path("results/LectureSnap")

FOLDERS = {
    "Original": BASE / "distorted_flat",
    "GeoTr": RESULTS / "full_geo",
    "GeoTr + IllTr": RESULTS / "full_ill",
    "Fine-tuned GeoTr": RESULTS / "finetuned_geo",
    "Fine-tuned GeoTr + IllTr": RESULTS / "finetuned_geo_ill",
    "Ground Truth": BASE / "ground_truth_flat",
}

def normalize(text):
    text = unicodedata.normalize("NFKC", text).lower()
    text = re.sub(r"[^\w\s]", " ", text)
    return " ".join(text.split())

def edit_distance(a, b):
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        current = [i]
        for j, cb in enumerate(b, 1):
            current.append(min(
                current[-1] + 1,
                previous[j] + 1,
                previous[j - 1] + (ca != cb)
            ))
        previous = current
    return previous[-1]

def extract_text(path):
    with Image.open(path) as img:
        return normalize(pytesseract.image_to_string(
            img.convert("RGB"), config="--oem 3 --psm 6"
        ))

ground_truth = sorted(FOLDERS["Ground Truth"].glob("*.png"))
print(f"Ground-truth images found: {len(ground_truth)}")

if len(ground_truth) != 225:
    raise RuntimeError("Expected exactly 225 ground-truth images.")

methods = [m for m in FOLDERS if m != "Ground Truth"]

# Verify every expected output exists before starting OCR
for gt_path in ground_truth:
    capture_name = gt_path.name.replace("_gth_", "_cap_")
    stem = Path(capture_name).stem

    expected = {
        "Original": FOLDERS["Original"] / capture_name,
        "GeoTr": FOLDERS["GeoTr"] / (stem + "_geo.png"),
        "GeoTr + IllTr": FOLDERS["GeoTr + IllTr"] / (stem + "_ill.png"),
        "Fine-tuned GeoTr": FOLDERS["Fine-tuned GeoTr"] / (stem + "_geo.png"),
        "Fine-tuned GeoTr + IllTr": FOLDERS["Fine-tuned GeoTr + IllTr"] / (stem + "_ill.png"),
    }

    for method, path in expected.items():
        if not path.exists():
            raise FileNotFoundError(f"Missing {method} output: {path}")

print("All five methods have 225 matching images.")
print("Starting OCR evaluation...")

rows = []
stats = {
    method: {
        "char_errors": 0, "ref_chars": 0,
        "word_errors": 0, "ref_words": 0,
        "cer_sum": 0.0, "wer_sum": 0.0,
        "valid_cer": 0, "valid_wer": 0, "images": 0
    }
    for method in methods
}

for index, gt_path in enumerate(ground_truth, 1):
    capture_name = gt_path.name.replace("_gth_", "_cap_")
    stem = Path(capture_name).stem
    reference = extract_text(gt_path)
    ref_words = reference.split()

    paths = {
        "Original": FOLDERS["Original"] / capture_name,
        "GeoTr": FOLDERS["GeoTr"] / (stem + "_geo.png"),
        "GeoTr + IllTr": FOLDERS["GeoTr + IllTr"] / (stem + "_ill.png"),
        "Fine-tuned GeoTr": FOLDERS["Fine-tuned GeoTr"] / (stem + "_geo.png"),
        "Fine-tuned GeoTr + IllTr": FOLDERS["Fine-tuned GeoTr + IllTr"] / (stem + "_ill.png"),
    }

    for method, path in paths.items():
        prediction = extract_text(path)
        pred_words = prediction.split()

        char_errors = edit_distance(prediction, reference)
        word_errors = edit_distance(pred_words, ref_words)

        ref_chars = len(reference)
        n_ref_words = len(ref_words)

        cer = char_errors / ref_chars if ref_chars else None
        wer = word_errors / n_ref_words if n_ref_words else None

        s = stats[method]
        s["images"] += 1
        s["char_errors"] += char_errors
        s["ref_chars"] += ref_chars
        s["word_errors"] += word_errors
        s["ref_words"] += n_ref_words

        if cer is not None:
            s["cer_sum"] += cer
            s["valid_cer"] += 1
        if wer is not None:
            s["wer_sum"] += wer
            s["valid_wer"] += 1

        rows.append({
            "image": gt_path.name,
            "method": method,
            "CER": cer,
            "WER": wer,
            "char_errors": char_errors,
            "reference_chars": ref_chars,
            "word_errors": word_errors,
            "reference_words": n_ref_words,
        })

    if index % 25 == 0:
        print(f"Processed {index}/225 image pairs")

output = RESULTS / "finetuned_ocr"
output.mkdir(parents=True, exist_ok=True)

with open(output / "individual_results.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)

summary_rows = []

for method, s in stats.items():
    summary_rows.append({
        "method": method,
        "images": s["images"],
        "overall_CER": s["char_errors"] / s["ref_chars"] if s["ref_chars"] else "",
        "overall_WER": s["word_errors"] / s["ref_words"] if s["ref_words"] else "",
        "average_image_CER": s["cer_sum"] / s["valid_cer"] if s["valid_cer"] else "",
        "average_image_WER": s["wer_sum"] / s["valid_wer"] if s["valid_wer"] else "",
    })

with open(output / "summary_results.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=summary_rows[0].keys())
    writer.writeheader()
    writer.writerows(summary_rows)

print("\n========== OCR EVALUATION SUMMARY ==========")

for row in summary_rows:
    print(f"\n{row['method']} ({row['images']} images)")
    print(f"Overall CER:       {row['overall_CER']:.4f}")
    print(f"Overall WER:       {row['overall_WER']:.4f}")
    print(f"Average image CER: {row['average_image_CER']:.4f}")
    print(f"Average image WER: {row['average_image_WER']:.4f}")

print(f"\nResults saved in: {output.resolve()}")
