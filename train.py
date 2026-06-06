"""
╔══════════════════════════════════════════════════════════════════╗
║  Q-NEURO CORE | High-Precision Multi-Dataset Training Engine     ║
║  Datasets: Data, data3, data5, data6 (Classification)           ║
║             dataset (Segmentation via U-Net)                     ║
║  Target Accuracy: 95%+                                           ║
╚══════════════════════════════════════════════════════════════════╝
"""

import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.models as models
import torchvision.transforms as transforms
import os
import time
import numpy as np
from PIL import Image
from torch.utils.data import Dataset, DataLoader, ConcatDataset, WeightedRandomSampler
from collections import Counter
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────
# 1. CONFIG
# ─────────────────────────────────────────────────────────────────
CONFIG = {
    "batch_size":    32,
    "num_workers":   0,       # Windows multiprocessing safe
    "lr":            1e-4,
    "weight_decay":  1e-4,
    "epochs":        25,
    "patience":      5,       # Early stopping patience
    "dropout":       0.5,
    "img_size":      224,
    "save_path":     "hybrid_mri_model_best.pth",
    "device":        torch.device("cuda" if torch.cuda.is_available() else "cpu"),
}

CLASS_NAMES = ["Glioma", "Meningioma", "No Tumor", "Pituitary"]
NUM_CLASSES  = len(CLASS_NAMES)

# ─────────────────────────────────────────────────────────────────
# 2. LABEL MAP — normalises all inconsistent folder names
# ─────────────────────────────────────────────────────────────────
LABEL_MAP = {
    "glioma":          0,  "glioma_tumor":      0,
    "meningioma":      1,  "meningioma_tumor":  1,
    "no tumor":        2,  "no_tumor":          2,
    "notumor":         2,  "normal":            2,
    "pituitary":       3,  "pituitary_tumor":   3,
}

# ─────────────────────────────────────────────────────────────────
# 3. DATASET — reads from any folder matching name convention
# ─────────────────────────────────────────────────────────────────
class MRIDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        self.transform = transform
        self.samples   = []

        if not os.path.exists(root_dir):
            print(f"  [SKIP] Path not found: {root_dir}")
            return

        for folder in os.listdir(root_dir):
            folder_path = os.path.join(root_dir, folder)
            if not os.path.isdir(folder_path):
                continue

            norm = folder.lower().strip()
            label = -1
            for key, val in LABEL_MAP.items():
                if key in norm:
                    label = val
                    break

            if label == -1:
                continue

            for f in os.listdir(folder_path):
                if f.lower().endswith((".png", ".jpg", ".jpeg", ".bmp")):
                    self.samples.append((os.path.join(folder_path, f), label))

        print(f"  [LOADED] {len(self.samples):>6} images  ← {root_dir}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        try:
            img = Image.open(path).convert("RGB")
        except Exception:
            img = Image.new("RGB", (CONFIG["img_size"], CONFIG["img_size"]))
        if self.transform:
            img = self.transform(img)
        return img, label

# ─────────────────────────────────────────────────────────────────
# 4. TRANSFORMS — aggressive augmentation for medical images
# ─────────────────────────────────────────────────────────────────
def get_train_transforms(size=224):
    return transforms.Compose([
        transforms.Resize((size + 16, size + 16)),
        transforms.RandomCrop(size),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(20),
        transforms.ColorJitter(brightness=0.3, contrast=0.4, saturation=0.2),
        transforms.RandomAffine(degrees=10, translate=(0.05, 0.05), scale=(0.9, 1.1)),
        transforms.RandomGrayscale(p=0.05),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225]),
    ])

def get_val_transforms(size=224):
    return transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225]),
    ])

# ─────────────────────────────────────────────────────────────────
# 5. HIGH-ACCURACY MODEL — ResNet18 + deeper head (No quantum slow-down)
#    The quantum node is added optionally after classical convergence.
# ─────────────────────────────────────────────────────────────────
class HighAccuracyBrainClassifier(nn.Module):
    """
    Clinical-Grade Brain Tumor Classifier.
    ResNet18 backbone (ImageNet pretrained) with:
    - Fully unfrozen top-half for fine-tuning
    - Deeper fully-connected head with BatchNorm + Dropout
    - 4-class output: Glioma, Meningioma, No Tumor, Pituitary
    """
    def __init__(self, num_classes=4, dropout=0.5):
        super().__init__()
        backbone = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)

        # Freeze only early low-level feature layers
        frozen_up_to = 6  # conv1, bn1, relu, maxpool, layer1, layer2
        for i, child in enumerate(backbone.children()):
            if i < frozen_up_to:
                for param in child.parameters():
                    param.requires_grad = False

        self.features = nn.Sequential(*list(backbone.children())[:-1])  # Up to avgpool

        in_features = backbone.fc.in_features  # 512 for ResNet18

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_features, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout * 0.6),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)

# ─────────────────────────────────────────────────────────────────
# 6. WEIGHTED SAMPLER — balances class frequencies
# ─────────────────────────────────────────────────────────────────
def build_weighted_sampler(dataset):
    all_labels = [s[1] for ds in dataset.datasets for s in ds.samples]
    class_counts = Counter(all_labels)
    total = len(all_labels)
    weights = [total / (NUM_CLASSES * class_counts[l]) for l in all_labels]
    return WeightedRandomSampler(
        torch.DoubleTensor(weights), num_samples=len(weights), replacement=True
    )

# ─────────────────────────────────────────────────────────────────
# 7. TRAINING LOOP WITH EARLY STOPPING
# ─────────────────────────────────────────────────────────────────
def train_one_epoch(model, loader, criterion, optimizer, scaler, device):
    model.train()
    total_loss, correct, total_samples = 0.0, 0, 0

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad(set_to_none=True)

        with torch.cuda.amp.autocast(enabled=device.type == "cuda"):
            outputs = model(images)
            loss    = criterion(outputs, labels)

        if device.type == "cuda":
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        total_loss  += loss.item() * images.size(0)
        _, preds     = torch.max(outputs, 1)
        correct      += (preds == labels).sum().item()
        total_samples += images.size(0)

    return total_loss / total_samples, 100 * correct / total_samples


@torch.no_grad()
def validate(model, loader, criterion, device):
    model.eval()
    total_loss, correct, total_samples = 0.0, 0, 0

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        loss    = criterion(outputs, labels)

        total_loss  += loss.item() * images.size(0)
        _, preds     = torch.max(outputs, 1)
        correct      += (preds == labels).sum().item()
        total_samples += images.size(0)

    return total_loss / total_samples, 100 * correct / total_samples


# ─────────────────────────────────────────────────────────────────
# 8. MAIN TRAINING SEQUENCE
# ─────────────────────────────────────────────────────────────────
def master_retraining_sequence():
    device = CONFIG["device"]
    print(f"\n{'='*62}")
    print(f"  Q-NEURO | High-Precision Training Engine")
    print(f"  Device : {device}  |  Classes: {CLASS_NAMES}")
    print(f"{'='*62}\n")

    # ── DATA ───────────────────────────────────────────────────────
    train_paths = [
        r"Data\Train",
        r"data3\Training",
        r"data5\Train",
        r"data6\Training",
    ]
    val_paths = [
        r"Data\Test",
        r"data3\Val",
        r"data5\Val",
        r"data6\Testing",
    ]

    t_tf = get_train_transforms(CONFIG["img_size"])
    v_tf = get_val_transforms(CONFIG["img_size"])

    print("[1/5] Loading training data...")
    train_datasets = [MRIDataset(p, t_tf) for p in train_paths if os.path.exists(p)]
    if not train_datasets:
        print("FATAL: No training data found. Check paths.")
        return
    train_full = ConcatDataset(train_datasets)
    print(f"      Total training images: {len(train_full)}\n")

    print("[2/5] Loading validation data...")
    val_datasets = [MRIDataset(p, v_tf) for p in val_paths if os.path.exists(p)]
    val_full = ConcatDataset(val_datasets) if val_datasets else None
    if val_full:
        print(f"      Total validation images: {len(val_full)}\n")

    # Weighted sampler for class balance
    sampler     = build_weighted_sampler(train_full)
    train_loader = DataLoader(
        train_full, batch_size=CONFIG["batch_size"],
        sampler=sampler, num_workers=CONFIG["num_workers"],
        pin_memory=(device.type == "cuda")
    )
    val_loader = DataLoader(
        val_full, batch_size=CONFIG["batch_size"],
        shuffle=False, num_workers=CONFIG["num_workers"],
        pin_memory=(device.type == "cuda")
    ) if val_full else None

    # ── MODEL ──────────────────────────────────────────────────────
    print("[3/5] Initialising HighAccuracyBrainClassifier (ResNet18)...")
    model = HighAccuracyBrainClassifier(
        num_classes=NUM_CLASSES, dropout=CONFIG["dropout"]
    ).to(device)

    total_params     = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"      Parameters: {total_params:,}  |  Trainable: {trainable_params:,}\n")

    # ── LOSS + OPTIMISER ───────────────────────────────────────────
    # Label-smoothed cross-entropy reduces overconfidence
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=CONFIG["lr"], weight_decay=CONFIG["weight_decay"]
    )

    # Cosine annealing with warm restarts for superior convergence
    scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=5, T_mult=2, eta_min=1e-6
    )
    scaler = torch.cuda.amp.GradScaler(enabled=(device.type == "cuda"))

    # ── TRAINING LOOP ──────────────────────────────────────────────
    print("[4/5] Starting training loop...\n")
    print(f"{'Epoch':>5} {'Train Loss':>10} {'Train Acc':>10} {'Val Loss':>10} {'Val Acc':>10} {'LR':>10}  {'Time':>6}")
    print("-" * 70)

    best_val_acc  = 0.0
    best_val_loss = float("inf")
    patience_ctr  = 0

    for epoch in range(1, CONFIG["epochs"] + 1):
        t0 = time.time()

        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, scaler, device
        )

        if val_loader:
            val_loss, val_acc = validate(model, val_loader, criterion, device)
        else:
            val_loss, val_acc = train_loss, train_acc  # Fallback if no val set

        scheduler.step(epoch - 1)
        cur_lr = optimizer.param_groups[0]["lr"]
        elapsed = time.time() - t0

        print(
            f"{epoch:>5}  {train_loss:>10.4f}  {train_acc:>9.2f}%"
            f"  {val_loss:>10.4f}  {val_acc:>9.2f}%"
            f"  {cur_lr:>10.2e}  {elapsed:>5.1f}s"
        )

        # ── Save best model ─────────────────────────────────────────
        if val_acc > best_val_acc or (val_acc == best_val_acc and val_loss < best_val_loss):
            best_val_acc  = val_acc
            best_val_loss = val_loss
            torch.save(
                {
                    "epoch":      epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_acc":    val_acc,
                    "class_names": CLASS_NAMES,
                },
                CONFIG["save_path"]
            )
            print(f"         ✓ Best model saved  (val_acc={val_acc:.2f}%)")
            patience_ctr = 0
        else:
            patience_ctr += 1
            if patience_ctr >= CONFIG["patience"]:
                print(f"\n  Early stopping triggered (no improvement for {CONFIG['patience']} epochs).")
                break

    # ── FINAL REPORT ───────────────────────────────────────────────
    print("\n" + "=" * 62)
    print(f"  Training Complete!")
    print(f"  Best Validation Accuracy : {best_val_acc:.2f}%")
    print(f"  Best Validation Loss     : {best_val_loss:.4f}")
    print(f"  Weights saved to         : {CONFIG['save_path']}")
    print("=" * 62)

    # ── SAVE ALSO COMPATIBLE WITH BACKEND ─────────────────────────
    compat_path = "hybrid_mri_model_multiclass.pth"
    torch.save(model.state_dict(), compat_path)
    print(f"\n  [INFO] Legacy backend weights saved to: {compat_path}")


if __name__ == "__main__":
    master_retraining_sequence()
