import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as transforms
import os
import glob
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report, roc_curve, auc
from sklearn.preprocessing import label_binarize

# ── High-Accuracy Brain Classifier ──────────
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

def generate_academic_graphs():
    print("[SYSTEM] Initializing Scientific Graph Generation Engine...")
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = HighAccuracyBrainClassifier(num_classes=4)
    weights_path = "hybrid_mri_model_best.pth"
    
    if os.path.exists(weights_path):
        ckpt = torch.load(weights_path, map_location=device)
        state = ckpt.get("model_state_dict", ckpt)
        model.load_state_dict(state)
        print(f"[SYSTEM] Loaded Final Weights: {weights_path}")
    else:
        print("[ERROR] Could not find weights.")
        return
        
    model = model.to(device).eval()

    transforms_proc = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    CLASS_NAMES = ["Glioma", "Meningioma", "No Tumor", "Pituitary"]
    GT_FOLDERS = {
        0: ["glioma", "glioma_tumor"],
        1: ["meningioma", "meningioma_tumor"],
        2: ["no tumor", "no_tumor", "notumor"],
        3: ["pituitary", "pituitary_tumor"]
    }
    ROOT_DIRS = ["Data/Test", "data3/Testing", "data5/Val"]

    true_labels = []
    pred_labels = []
    all_probs = []

    print("[SYSTEM] Aggregating Testing Datasets across branches...")
    for gt_idx, folder_names in GT_FOLDERS.items():
        all_files = []
        for root in ROOT_DIRS:
            for fname in folder_names:
                path = os.path.join(root, fname)
                if os.path.exists(path):
                    files = glob.glob(os.path.join(path, "*.*"))
                    all_files.extend([f for f in files if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
        
        print(f"   [+] Discovered {len(all_files)} samples for {CLASS_NAMES[gt_idx]}")
        
        # Prevent huge testing overhead by capping limits to an organized subset per class if huge.
        subset = all_files[:300] if len(all_files) > 300 else all_files
        
        for f in subset:
            try:
                img = Image.open(f).convert("RGB")
                tensor = transforms_proc(img).unsqueeze(0).to(device)
                with torch.no_grad():
                    logits = model(tensor)
                    probs = torch.softmax(logits, dim=1)
                    pred = torch.argmax(probs, dim=1).item()
                    
                true_labels.append(gt_idx)
                pred_labels.append(pred)
                all_probs.append(probs.cpu().squeeze().numpy())
            except Exception as e:
                pass

    true_labels = np.array(true_labels)
    pred_labels = np.array(pred_labels)
    all_probs = np.array(all_probs)

    print("\n[SYSTEM] Generating Classification Report...")
    report = classification_report(true_labels, pred_labels, target_names=CLASS_NAMES, digits=4)
    with open("classification_report.txt", "w") as f:
        f.write("RESNET18 HIGH-ACCURACY BRAIN CLASSIFIER - OOD REPORT\n")
        f.write("=" * 65 + "\n")
        f.write(report)
    print("   ✓ Saved to classification_report.txt")

    print("[SYSTEM] Rendering Academic Confusion Matrix...")
    cm = confusion_matrix(true_labels, pred_labels)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES,
                linewidths=1, linecolor='black')
    plt.title('Diagnostic Confusion Matrix', fontsize=16, fontweight='bold', pad=15)
    plt.ylabel('True Anatomical Condition', fontsize=12, fontweight='bold')
    plt.xlabel('AI Predicted Condition', fontsize=12, fontweight='bold')
    plt.xticks(rotation=45)
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig('confusion_matrix.png', dpi=300, transparent=False)
    plt.close()
    print("   ✓ Saved to confusion_matrix.png")

    print("[SYSTEM] Rendering Multi-Class ROC Curves...")
    n_classes = 4
    y_test_bin = label_binarize(true_labels, classes=[0, 1, 2, 3])
    
    fpr = dict()
    tpr = dict()
    roc_auc = dict()
    for i in range(n_classes):
        fpr[i], tpr[i], _ = roc_curve(y_test_bin[:, i], all_probs[:, i])
        roc_auc[i] = auc(fpr[i], tpr[i])
        
    plt.figure(figsize=(9, 7))
    colors = ['#ff0055', '#ffaa00', '#00ff8c', '#aa44ff']
    for i, color in zip(range(n_classes), colors):
        plt.plot(fpr[i], tpr[i], color=color, lw=2.5,
                 label=f'{CLASS_NAMES[i]} (AUC = {roc_auc[i]:.4f})')
                 
    plt.plot([0, 1], [0, 1], 'k--', lw=2, alpha=0.5, label='Random Guessing (AUC = 0.500)')
    plt.xlim([-0.05, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate (FPR)', fontsize=12, fontweight='bold')
    plt.ylabel('True Positive Rate (TPR)', fontsize=12, fontweight='bold')
    plt.title('Receiver Operating Characteristic (ROC)', fontsize=16, fontweight='bold', pad=15)
    plt.legend(loc="lower right", prop={'size': 11})
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.tight_layout()
    plt.savefig('roc_curves.png', dpi=300, transparent=False)
    plt.close()
    print("   ✓ Saved to roc_curves.png")
    
    print("\n[SUCCESS] All academic artifacts have been securely generated!")

if __name__ == "__main__":
    generate_academic_graphs()
