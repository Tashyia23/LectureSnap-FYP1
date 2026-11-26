import os
import csv
import cv2
import time
import random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from models import restormer_arch

# ============================================================
# CONFIGURATION
# ============================================================
MANIFEST = "/home/juhi/datasets/LectureSnap/lecturesnap_manifest.csv"
PRETRAINED = "/home/juhi/projects/DocRes/checkpoints/docres.pkl"
OUTPUT_DIR = "/home/juhi/projects/DocRes/checkpoints/lecturesnap_appearance_full"

IMAGE_SIZE = 256
BATCH_SIZE = 4
EPOCHS = 10
LEARNING_RATE = 1e-5
NUM_WORKERS = 4
SEED = 42

os.makedirs(OUTPUT_DIR, exist_ok=True)

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

if not torch.cuda.is_available():
    raise RuntimeError("CUDA is not available.")

device = torch.device("cuda:0")
torch.cuda.set_device(0)

# ============================================================
# APPEARANCE PROMPT (FROM ORIGINAL DOCRES IMPLEMENTATION)
# ============================================================
def appearance_prompt(img):
    h, w = img.shape[:2]
    resized = cv2.resize(img, (1024, 1024))
    planes = cv2.split(resized)
    result = []

    for plane in planes:
        dilated = cv2.dilate(plane, np.ones((7, 7), np.uint8))
        background = cv2.medianBlur(dilated, 21)
        diff = 255 - cv2.absdiff(plane, background)
        norm = cv2.normalize(
            diff, None, 0, 255,
            cv2.NORM_MINMAX, dtype=cv2.CV_8UC1
        )
        result.append(norm)

    prompt = cv2.merge(result)
    return cv2.resize(prompt, (w, h))


def augment_appearance(img):
    img = img.astype(np.float32)

    if random.random() <= 0.8:
        ratio = random.uniform(0.5, 1.3)
        img *= ratio
        img = np.clip(img, 0, 255)

    if random.random() <= 0.8:
        ratio = random.uniform(0.5, 1.3)
        gray = cv2.cvtColor(img.astype(np.uint8), cv2.COLOR_BGR2GRAY)
        mean = np.mean(gray)
        img = img * ratio + mean * (1 - ratio)
        img = np.clip(img, 0, 255)

    if random.random() <= 0.8:
        ratio = random.uniform(0.1, 0.3)
        colour = np.random.randint(50, 200, 3).reshape(1, 1, 3)
        colour = colour * ratio
        img = img * (1 - ratio) + colour
        img = np.clip(img, 0, 255)

    return img.astype(np.uint8)


# ============================================================
# DATASET
# ============================================================
class LectureSnapDataset(Dataset):
    def __init__(self, split):
        self.split = split
        self.records = []

        with open(MANIFEST, newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                if row["split"] == split:
                    self.records.append(row)

        if not self.records:
            raise RuntimeError(f"No records found for split: {split}")

        print(f"{split}: {len(self.records)} pairs")

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        row = self.records[index]

        inp = cv2.imread(row["input_path"])
        gt = cv2.imread(row["gt_path"])

        if inp is None or gt is None:
            raise RuntimeError(
                f"Could not read pair:\n{row['input_path']}\n{row['gt_path']}"
            )

        # Resize both images to the fixed model input size.
        inp = cv2.resize(inp, (IMAGE_SIZE, IMAGE_SIZE),
                         interpolation=cv2.INTER_AREA)
        gt = cv2.resize(gt, (IMAGE_SIZE, IMAGE_SIZE),
                        interpolation=cv2.INTER_AREA)

        if self.split == "train":
            inp = augment_appearance(inp)

        prompt = appearance_prompt(inp)

        inp = inp.astype(np.float32) / 255.0
        gt = gt.astype(np.float32) / 255.0
        prompt = prompt.astype(np.float32) / 255.0

        inp = torch.from_numpy(inp.transpose(2, 0, 1).copy())
        gt = torch.from_numpy(gt.transpose(2, 0, 1).copy())
        prompt = torch.from_numpy(prompt.transpose(2, 0, 1).copy())

        return torch.cat([inp, prompt], dim=0), gt


# ============================================================
# MODEL
# ============================================================
model = restormer_arch.Restormer(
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
).to(device)

print("\nLoading pretrained DocRes checkpoint...")
checkpoint = torch.load(PRETRAINED, map_location="cpu")
state = checkpoint["model_state"]

# Remove DDP module prefixes if present.
state = {
    k.replace("module.", "", 1) if k.startswith("module.") else k: v
    for k, v in state.items()
}

model.load_state_dict(state, strict=True)
print("Pretrained DocRes weights loaded successfully.")

# ============================================================
# DATA LOADERS
# ============================================================
train_dataset = LectureSnapDataset("train")
val_dataset = LectureSnapDataset("validation")

if len(train_dataset) != 1050 or len(val_dataset) != 225:
    raise RuntimeError(
        f"Unexpected dataset sizes: train={len(train_dataset)}, "
        f"validation={len(val_dataset)}"
    )

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=NUM_WORKERS,
    pin_memory=True,
    drop_last=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS,
    pin_memory=True
)

# ============================================================
# OPTIMISER AND MIXED PRECISION
# ============================================================
criterion = nn.L1Loss()
optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=5e-4
)

scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
    optimizer, T_max=EPOCHS, eta_min=1e-6
)

scaler = torch.cuda.amp.GradScaler()
best_val_loss = float("inf")

log_path = os.path.join(OUTPUT_DIR, "training_log.csv")

with open(log_path, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["epoch", "train_l1", "validation_l1", "learning_rate"])

# ============================================================
# TRAINING
# ============================================================
print("\n===== STARTING APPEARANCE FINE-TUNING =====")
print(f"GPU: {torch.cuda.get_device_name(0)}")
print(f"Training pairs: {len(train_dataset)}")
print(f"Validation pairs: {len(val_dataset)}")
print(f"Batch size: {BATCH_SIZE}")
print(f"Epochs: {EPOCHS}")
print(f"Learning rate: {LEARNING_RATE}")
print(f"Output: {OUTPUT_DIR}\n")

for epoch in range(1, EPOCHS + 1):
    start = time.time()
    model.train()
    train_loss = 0.0
    train_batches = 0

    for inputs, targets in train_loader:
        inputs = inputs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        with torch.cuda.amp.autocast():
            predictions = model(inputs, "appearance")
            loss = criterion(predictions, targets)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        train_loss += loss.item()
        train_batches += 1

    avg_train = train_loss / max(train_batches, 1)

    # ---------------- VALIDATION ----------------
    model.eval()
    val_loss = 0.0
    val_batches = 0

    with torch.no_grad():
        for inputs, targets in val_loader:
            inputs = inputs.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            with torch.cuda.amp.autocast():
                predictions = model(inputs, "appearance")
                loss = criterion(predictions, targets)

            val_loss += loss.item()
            val_batches += 1

    avg_val = val_loss / max(val_batches, 1)
    current_lr = optimizer.param_groups[0]["lr"]

    scheduler.step()

    elapsed = time.time() - start

    print(
        f"Epoch [{epoch}/{EPOCHS}] "
        f"Train L1: {avg_train:.6f} "
        f"Val L1: {avg_val:.6f} "
        f"LR: {current_lr:.8f} "
        f"Time: {elapsed / 60:.1f} min",
        flush=True
    )

    with open(log_path, "a", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([epoch, avg_train, avg_val, current_lr])

    state = {
        "epoch": epoch,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "train_l1": avg_train,
        "validation_l1": avg_val
    }

    torch.save(state, os.path.join(OUTPUT_DIR, "latest_checkpoint.pth"))

    if avg_val < best_val_loss:
        best_val_loss = avg_val
        torch.save(state, os.path.join(OUTPUT_DIR, "best_checkpoint.pth"))
        print("  -> Best checkpoint updated.", flush=True)

print("\n===== FINE-TUNING COMPLETED =====")
print("Best validation L1:", best_val_loss)
print("Best checkpoint:", os.path.join(OUTPUT_DIR, "best_checkpoint.pth"))
print("Training log:", log_path)
