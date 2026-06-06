import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as transforms
import os
import random
import glob
from PIL import Image

# ── High-Accuracy Brain Classifier (matching backend) ──────────
class HighAccuracyBrainClassifier(nn.Module):
    def __init__(self, num_classes=4, dropout=0.5):
        super().__init__()
        backbone = models.resnet18(weights=None)
        self.features = nn.Sequential(*list(backbone.children())[:-1])
        in_features = backbone.fc.in_features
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

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = HighAccuracyBrainClassifier(num_classes=4)
weights_path = "hybrid_mri_model_best.pth"

if os.path.exists(weights_path):
    ckpt = torch.load(weights_path, map_location=device)
    state = ckpt.get("model_state_dict", ckpt)
    model.load_state_dict(state)
    print(f"Loaded: {weights_path}")
model = model.to(device).eval()

transforms_proc = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

CLASS_NAMES = ["Glioma", "Meningioma", "No Tumor", "Pituitary"]
# The suspected Label Flip Audit
GT_FOLDERS = {
    0: ["glioma", "glioma_tumor"],
    1: ["meningioma", "meningioma_tumor"],
    2: ["no tumor", "no_tumor", "notumor"],
    3: ["pituitary", "pituitary_tumor"]
}

ROOT_DIRS = ["Data/Test", "data3/Testing", "data5/Val"]

print("-" * 50)
print("AUDIT START: Model Prediction Consistency")
print("-" * 50)

results = { i: {"correct": 0, "total": 0} for i in range(4) }

for gt_idx, folder_names in GT_FOLDERS.items():
    print(f"\nAudit for Class {gt_idx} ({CLASS_NAMES[gt_idx]}):")
    all_files = []
    for root in ROOT_DIRS:
        for fname in folder_names:
            path = os.path.join(root, fname)
            if os.path.exists(path):
                files = glob.glob(os.path.join(path, "*.*"))
                all_files.extend(files)
    
    if not all_files:
        print(f"  (No files found for {CLASS_NAMES[gt_idx]})")
        continue

    # Pick 5 random
    random.shuffle(all_files)
    sample = all_files[:5]
    
    for f in sample:
        img = Image.open(f).convert("RGB")
        tensor = transforms_proc(img).unsqueeze(0).to(device)
        with torch.no_grad():
            output = model(tensor)
            pred = torch.argmax(output, dim=1).item()
        
        status = "✓ CORRECT" if pred == gt_idx else f"✗ FAILED (Pred: {CLASS_NAMES[pred]})"
        print(f"  - {os.path.basename(f)[:30]:<30} | {status}")
        
        results[gt_idx]["total"] += 1
        if pred == gt_idx:
            results[gt_idx]["correct"] += 1

print("\n" + "="*50)
print("FINAL AUDIT SUMMARY")
print("="*50)
for i in range(4):
    c = results[i]["correct"]
    t = results[i]["total"]
    acc = (c/t)*100 if t > 0 else 0
    print(f"{CLASS_NAMES[i]:<12}: {acc:>6.2f}% ({c}/{t})")
print("="*50)
