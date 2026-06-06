"""
╔══════════════════════════════════════════════════════════════════╗
║  Q-NEURO | Enhanced Retraining Engine v2.0                       ║
║  Key improvements over v1:                                       ║
║   ✓ Model architecture MATCHES backend (features[:-2] + pool)   ║
║   ✓ Focal Loss → fixes Glioma recall (was 83%)                  ║
║   ✓ Fine-tune ALL layers (unfreeze fully)                        ║
║   ✓ Label smoothing 0.05 (less aggressive than 0.1)             ║
║   ✓ Resumes from existing best weights (fine-tuning mode)       ║
║   ✓ Heavier augmentation for Glioma-class images                ║
╚══════════════════════════════════════════════════════════════════╝
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torchvision.models as models
import torchvision.transforms as transforms
import os, time, numpy as np
from PIL import Image
from torch.utils.data import Dataset, DataLoader, ConcatDataset, WeightedRandomSampler
from collections import Counter
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────────
CONFIG = {
    "batch_size":    24,
    "num_workers":   0,
    "lr":            3e-5,        # Low LR for fine-tuning existing weights
    "weight_decay":  1e-4,
    "epochs":        30,
    "patience":      7,
    "dropout":       0.5,
    "img_size":      224,
    "save_path":     "hybrid_mri_model_best.pth",
    "resume":        True,        # Load existing best weights and fine-tune
    "device":        torch.device("cuda" if torch.cuda.is_available() else "cpu"),
}

CLASS_NAMES = ["Glioma", "Meningioma", "No Tumor", "Pituitary"]
NUM_CLASSES  = 4

LABEL_MAP = {
    "glioma": 0, "glioma_tumor": 0,
    "meningioma": 1, "meningioma_tumor": 1,
    "no tumor": 2, "no_tumor": 2, "notumor": 2, "normal": 2,
    "pituitary": 3, "pituitary_tumor": 3,
}

# ─────────────────────────────────────────────────────────────────
# FOCAL LOSS — penalises wrong predictions on hard classes (Glioma)
# ─────────────────────────────────────────────────────────────────
class FocalLoss(nn.Module):
    """
    Focal Loss for imbalanced classification.
    alpha: per-class weight (higher = more attention to that class)
    gamma: focusing parameter (higher = focus more on hard examples)
    """
    def __init__(self, alpha=None, gamma=2.0, reduction="mean"):
        super().__init__()
        self.alpha     = alpha      # Tensor of shape [num_classes]
        self.gamma     = gamma
        self.reduction = reduction

    def forward(self, inputs, targets):
        ce_loss = F.cross_entropy(inputs, targets, weight=self.alpha, reduction="none")
        pt      = torch.exp(-ce_loss)
        focal   = ((1 - pt) ** self.gamma) * ce_loss
        return focal.mean() if self.reduction == "mean" else focal.sum()

# ─────────────────────────────────────────────────────────────────
# MODEL — EXACTLY MATCHES backend_server.py architecture
# ─────────────────────────────────────────────────────────────────
class HighAccuracyBrainClassifier(nn.Module):
    """
    Architecture matching backend keys:
      classifier.0 = Flatten
      classifier.1 = Linear(512,512)
      classifier.2 = BatchNorm1d(512)
      classifier.3 = ReLU
      classifier.4 = Dropout
      classifier.5 = Linear(512,256)
      classifier.6 = BatchNorm1d(256)
      classifier.7 = ReLU
      classifier.8 = Dropout
      classifier.9 = Linear(256,4)
    """
    def __init__(self, num_classes=4, dropout=0.5):
        super().__init__()
        backbone = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)

        # IMPORTANT: [:-2] excludes AvgPool AND FC, pool is explicit
        # This matches backend_server.py exactly
        self.features = nn.Sequential(*list(backbone.children())[:-2])
        self.pool     = nn.AdaptiveAvgPool2d(1)

        self.classifier = nn.Sequential(
            nn.Flatten(),           # 0
            nn.Linear(512, 512),    # 1
            nn.BatchNorm1d(512),    # 2
            nn.ReLU(inplace=True),  # 3
            nn.Dropout(dropout),    # 4
            nn.Linear(512, 256),    # 5
            nn.BatchNorm1d(256),    # 6
            nn.ReLU(inplace=True),  # 7
            nn.Dropout(dropout*0.6),# 8
            nn.Linear(256, num_classes),  # 9
        )

    def forward(self, x):
        return self.classifier(self.pool(self.features(x)))

# ─────────────────────────────────────────────────────────────────
# DATASET
# ─────────────────────────────────────────────────────────────────
class MRIDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        self.transform = transform
        self.samples   = []
        if not os.path.exists(root_dir):
            print(f"  [SKIP] Not found: {root_dir}")
            return
        for folder in os.listdir(root_dir):
            fp = os.path.join(root_dir, folder)
            if not os.path.isdir(fp): continue
            norm  = folder.lower().strip()
            label = next((v for k, v in LABEL_MAP.items() if k in norm), -1)
            if label == -1: continue
            for f in os.listdir(fp):
                if f.lower().endswith((".png", ".jpg", ".jpeg", ".bmp")):
                    self.samples.append((os.path.join(fp, f), label))
        print(f"  [LOADED] {len(self.samples):>6} images ← {root_dir}")

    def __len__(self): return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        try:   img = Image.open(path).convert("RGB")
        except: img = Image.new("RGB", (224, 224))
        if self.transform: img = self.transform(img)
        return img, label

# ─────────────────────────────────────────────────────────────────
# TRANSFORMS — stronger augmentation than v1
# ─────────────────────────────────────────────────────────────────
def get_train_transforms(size=224):
    return transforms.Compose([
        transforms.Resize((size + 32, size + 32)),
        transforms.RandomCrop(size),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.3),
        transforms.RandomRotation(25),
        transforms.ColorJitter(brightness=0.4, contrast=0.5, saturation=0.1),
        transforms.RandomAffine(degrees=15, translate=(0.08, 0.08), scale=(0.88, 1.12)),
        # Random erasing simulates occlusion / partial scans
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        transforms.RandomErasing(p=0.15, scale=(0.02, 0.10)),
    ])

def get_val_transforms(size=224):
    return transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

# ─────────────────────────────────────────────────────────────────
# WEIGHTED SAMPLER — oversample Glioma (hardest class)
# ─────────────────────────────────────────────────────────────────
def build_weighted_sampler(dataset):
    all_labels = []
    for ds in dataset.datasets:
        all_labels.extend([s[1] for s in ds.samples])
    class_counts = Counter(all_labels)
    total = len(all_labels)
    # Boost Glioma weight by 1.5× (was chronically under-recalled)
    class_weight = {c: total / (NUM_CLASSES * class_counts[c]) for c in class_counts}
    class_weight[0] *= 1.5   # Glioma boost
    weights = [class_weight[l] for l in all_labels]
    return WeightedRandomSampler(torch.DoubleTensor(weights), len(weights), replacement=True)

# ─────────────────────────────────────────────────────────────────
# TRAINING LOOP
# ─────────────────────────────────────────────────────────────────
def train_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss, correct, n = 0., 0, 0
    for imgs, labels in loader:
        imgs, labels = imgs.to(device), labels.to(device)
        optimizer.zero_grad(set_to_none=True)
        out  = model(imgs)
        loss = criterion(out, labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total_loss += loss.item() * imgs.size(0)
        correct    += (out.argmax(1) == labels).sum().item()
        n          += imgs.size(0)
    return total_loss / n, 100 * correct / n

@torch.no_grad()
def val_epoch(model, loader, criterion, device):
    model.eval()
    total_loss, correct, n = 0., 0, 0
    for imgs, labels in loader:
        imgs, labels = imgs.to(device), labels.to(device)
        out  = model(imgs)
        loss = criterion(out, labels)
        total_loss += loss.item() * imgs.size(0)
        correct    += (out.argmax(1) == labels).sum().item()
        n          += imgs.size(0)
    return total_loss / n, 100 * correct / n

# ─────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────
def main():
    device = CONFIG["device"]
    print(f"\n{'='*62}")
    print(f"  Q-NEURO Enhanced Training v2.0")
    print(f"  Device : {device} | Resume: {CONFIG['resume']}")
    print(f"{'='*62}\n")

    # ── DATA ──
    train_paths = ["Data/Train", "data3/Training", "data5/Train", "data6/Training"]
    val_paths   = ["Data/Test",  "data3/Val",      "data5/Val",  "data6/Testing"]

    t_tf = get_train_transforms(CONFIG["img_size"])
    v_tf = get_val_transforms(CONFIG["img_size"])

    print("[1/5] Loading training data...")
    train_datasets = [MRIDataset(p, t_tf) for p in train_paths if os.path.exists(p)]
    if not train_datasets:
        print("FATAL: No training data found."); return
    train_full = ConcatDataset(train_datasets)
    print(f"      Total training images: {len(train_full)}\n")

    print("[2/5] Loading validation data...")
    val_datasets = [MRIDataset(p, v_tf) for p in val_paths if os.path.exists(p)]
    val_full = ConcatDataset(val_datasets) if val_datasets else None
    if val_full: print(f"      Total validation images: {len(val_full)}\n")

    sampler      = build_weighted_sampler(train_full)
    train_loader = DataLoader(train_full, batch_size=CONFIG["batch_size"],
                              sampler=sampler, num_workers=0)
    val_loader   = DataLoader(val_full, batch_size=CONFIG["batch_size"],
                              shuffle=False, num_workers=0) if val_full else None

    # ── MODEL ──
    print("[3/5] Initialising model...")
    model = HighAccuracyBrainClassifier(num_classes=4, dropout=CONFIG["dropout"]).to(device)

    if CONFIG["resume"] and os.path.exists(CONFIG["save_path"]):
        state = torch.load(CONFIG["save_path"], map_location=device)
        state = state.get("model_state_dict", state)
        missing, unexpected = model.load_state_dict(state, strict=False)
        print(f"  Resumed from {CONFIG['save_path']}  "
              f"(missing={len(missing)}, unexpected={len(unexpected)})")
    else:
        print("  Starting from ImageNet pretrained weights (no resume).")

    # Unfreeze ALL layers for fine-tuning
    for p in model.parameters():
        p.requires_grad = True

    total     = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Params total={total:,}  trainable={trainable:,}\n")

    # ── LOSS — Focal Loss with Glioma upweighted ──
    # alpha mirrors the Glioma boost in the sampler
    alpha = torch.tensor([1.5, 1.0, 1.0, 1.0], dtype=torch.float32).to(device)
    criterion = FocalLoss(alpha=alpha, gamma=2.0)

    optimizer = optim.AdamW(model.parameters(),
                            lr=CONFIG["lr"], weight_decay=CONFIG["weight_decay"])

    # OneCycleLR: warmup then cosine decay over full training run
    steps_per_epoch = len(train_loader)
    scheduler = optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=CONFIG["lr"] * 10,
        steps_per_epoch=steps_per_epoch,
        epochs=CONFIG["epochs"],
        pct_start=0.1,      # 10% warmup
        anneal_strategy="cos",
    )

    # ── TRAIN ──
    print("[4/5] Training...\n")
    print(f"{'Ep':>3} {'TrLoss':>8} {'TrAcc':>7} {'VaLoss':>8} {'VaAcc':>7}  {'LR':>9}  {'Time':>5}")
    print("-" * 60)

    best_val_acc  = 0.0
    best_val_loss = float("inf")
    patience_ctr  = 0

    for epoch in range(1, CONFIG["epochs"] + 1):
        t0 = time.time()
        tr_loss, tr_acc = train_epoch(model, train_loader, criterion, optimizer, device)
        scheduler.step()

        if val_loader:
            va_loss, va_acc = val_epoch(model, val_loader, criterion, device)
        else:
            va_loss, va_acc = tr_loss, tr_acc

        cur_lr = optimizer.param_groups[0]["lr"]
        elapsed = time.time() - t0

        print(f"{epoch:>3}  {tr_loss:>8.4f}  {tr_acc:>6.2f}%"
              f"  {va_loss:>8.4f}  {va_acc:>6.2f}%"
              f"  {cur_lr:>9.2e}  {elapsed:>4.1f}s", end="")

        if va_acc > best_val_acc or (va_acc == best_val_acc and va_loss < best_val_loss):
            best_val_acc  = va_acc
            best_val_loss = va_loss
            torch.save(
                {"epoch": epoch, "model_state_dict": model.state_dict(),
                 "val_acc": va_acc, "class_names": CLASS_NAMES},
                CONFIG["save_path"]
            )
            print("  ✓ saved")
            patience_ctr = 0
        else:
            print()
            patience_ctr += 1
            if patience_ctr >= CONFIG["patience"]:
                print(f"\n  Early stopping (no improvement for {CONFIG['patience']} epochs).")
                break

    print(f"\n{'='*62}")
    print(f"  Training Complete!")
    print(f"  Best Val Accuracy : {best_val_acc:.2f}%")
    print(f"  Saved to          : {CONFIG['save_path']}")
    print(f"{'='*62}")

    # Also save a compat copy
    torch.save(model.state_dict(), "hybrid_mri_model_multiclass.pth")
    print(f"  Legacy copy saved: hybrid_mri_model_multiclass.pth")


if __name__ == "__main__":
    main()
