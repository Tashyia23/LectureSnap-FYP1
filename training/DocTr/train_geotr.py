import os
import glob
import random
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from seg import U2NETP
from GeoTr import GeoTr

# ---------------- Configuration ----------------
ROOT = "/home/juhi/datasets/LectureSnap/extracted/split"
TRAIN_DIR = f"{ROOT}/train/ground_truth"
VAL_DIR = f"{ROOT}/validation/ground_truth"
OUT_DIR = "results/LectureSnap/finetuned_geotr"

SIZE = 288
BATCH_SIZE = 4
EPOCHS = 20
LR = 1e-5
WORKERS = 4
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

os.makedirs(OUT_DIR, exist_ok=True)

# ---------------- Synthetic perspective data ----------------
class LectureDataset(Dataset):
    def __init__(self, folder, training):
        self.files = sorted(glob.glob(folder + "/**/*.png", recursive=True))
        self.training = training
        if not self.files:
            raise RuntimeError(f"No PNG files found in {folder}")

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        image = cv2.imread(self.files[idx])
        if image is None:
            raise RuntimeError(f"Cannot read {self.files[idx]}")

        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        clean = cv2.resize(image, (SIZE, SIZE)).astype(np.float32) / 255.0

        # Fixed transformations for validation; random for training.
        rng = random.Random() if self.training else random.Random(10000 + idx)

        src = np.float32([
            [0, 0], [SIZE - 1, 0],
            [SIZE - 1, SIZE - 1], [0, SIZE - 1]
        ])

        for _ in range(30):
            margin = 35
            dst = src + np.float32([
                [rng.uniform(-margin, margin), rng.uniform(-margin, margin)]
                for _ in range(4)
            ])
            dst = np.clip(dst, 0, SIZE - 1)

            if cv2.isContourConvex(dst.astype(np.int32).reshape(-1, 1, 2)):
                H = cv2.getPerspectiveTransform(src, dst)
                if abs(np.linalg.det(H)) > 1e-8:
                    break
        else:
            H = np.eye(3, dtype=np.float32)

        distorted = cv2.warpPerspective(
            clean, H, (SIZE, SIZE),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0)
        )

        # Backward mapping: clean output coordinates -> distorted input coordinates.
        yy, xx = np.meshgrid(
            np.arange(SIZE, dtype=np.float32),
            np.arange(SIZE, dtype=np.float32),
            indexing="ij"
        )
        points = np.stack([xx, yy, np.ones_like(xx)], axis=-1)
        mapped = points @ H.T

        denominator = np.where(np.abs(mapped[..., 2]) < 1e-8, 1e-8, mapped[..., 2])
        map_x = mapped[..., 0] / denominator
        map_y = mapped[..., 1] / denominator
        target = np.stack([map_x, map_y], axis=0).astype(np.float32)

        valid = (
            (map_x >= 0) & (map_x <= SIZE - 1) &
            (map_y >= 0) & (map_y <= SIZE - 1) &
            (np.abs(mapped[..., 2]) > 1e-8)
        ).astype(np.float32)

        distorted = torch.from_numpy(distorted.transpose(2, 0, 1).copy())
        target = torch.from_numpy(target)
        valid = torch.from_numpy(valid[None].copy())

        return distorted.float(), target.float(), valid.float()


# ---------------- Load pretrained models ----------------
print("Device:", DEVICE)

seg = U2NETP(3, 1).to(DEVICE)
seg_ckpt = torch.load("model_pretrained/seg.pth", map_location="cpu")
seg_ckpt = {k[6:]: v for k, v in seg_ckpt.items()}
seg.load_state_dict(seg_ckpt, strict=True)

for parameter in seg.parameters():
    parameter.requires_grad = False
seg.eval()

model = GeoTr(num_attn_layers=6).to(DEVICE)
geo_ckpt = torch.load("model_pretrained/geotr.pth", map_location="cpu")
geo_ckpt = {
    k.replace("module.", "", 1) if k.startswith("module.") else k: v
    for k, v in geo_ckpt.items()
}
model.load_state_dict(geo_ckpt, strict=True)

print("Pretrained GeoTr and U2NETP loaded successfully.")

# ---------------- Data loaders ----------------
train_data = LectureDataset(TRAIN_DIR, training=True)
val_data = LectureDataset(VAL_DIR, training=False)

train_loader = DataLoader(
    train_data, batch_size=BATCH_SIZE, shuffle=True,
    num_workers=WORKERS, pin_memory=True, drop_last=True
)
val_loader = DataLoader(
    val_data, batch_size=BATCH_SIZE, shuffle=False,
    num_workers=WORKERS, pin_memory=True
)

print("Training images:", len(train_data))
print("Validation images:", len(val_data))

# ---------------- Optimisation ----------------
optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-5)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode="min", factor=0.5, patience=2
)

best_val = float("inf")

def calculate_loss(prediction, target, valid):
    # Mean absolute coordinate error over valid sampling locations.
    error = torch.abs(prediction - target).sum(dim=1, keepdim=True)
    return (error * valid).sum() / (valid.sum() * 2 + 1e-8)

# ---------------- Training ----------------
for epoch in range(EPOCHS):
    model.train()
    seg.eval()
    train_total = 0.0

    for distorted, target, valid in train_loader:
        distorted = distorted.to(DEVICE, non_blocking=True)
        target = target.to(DEVICE, non_blocking=True)
        valid = valid.to(DEVICE, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        with torch.no_grad():
            mask_outputs = seg(distorted)
            mask = (mask_outputs[0] > 0.5).float()
            masked_input = distorted * mask

        prediction = model(masked_input)
        loss = calculate_loss(prediction, target, valid)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        train_total += loss.item()

    train_loss = train_total / len(train_loader)

    # ---------------- Validation ----------------
    model.eval()
    val_total = 0.0

    with torch.no_grad():
        for distorted, target, valid in val_loader:
            distorted = distorted.to(DEVICE, non_blocking=True)
            target = target.to(DEVICE, non_blocking=True)
            valid = valid.to(DEVICE, non_blocking=True)

            mask_outputs = seg(distorted)
            mask = (mask_outputs[0] > 0.5).float()
            prediction = model(distorted * mask)

            val_total += calculate_loss(prediction, target, valid).item()

    val_loss = val_total / len(val_loader)
    scheduler.step(val_loss)

    print(
        f"Epoch {epoch+1:02d}/{EPOCHS} | "
        f"Train Loss: {train_loss:.5f} | "
        f"Val Loss: {val_loss:.5f} | "
        f"LR: {optimizer.param_groups[0]['lr']:.2e}",
        flush=True
    )

    torch.save({
        "epoch": epoch + 1,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "train_loss": train_loss,
        "val_loss": val_loss
    }, f"{OUT_DIR}/latest_checkpoint.pth")

    if val_loss < best_val:
        best_val = val_loss
        torch.save(model.state_dict(), f"{OUT_DIR}/best_geotr.pth")
        print("Saved new best checkpoint.", flush=True)

print("Training complete. Best validation loss:", best_val)
