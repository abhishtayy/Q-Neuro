import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as transforms
import os, glob
from PIL import Image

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

device = torch.device('cpu')
model = HighAccuracyBrainClassifier(num_classes=4)
ckpt = torch.load('hybrid_mri_model_best.pth', map_location=device)
state = ckpt.get("model_state_dict", ckpt)
model.load_state_dict(state)
model.to(device).eval()

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

classes = ["Glioma", "Meningioma", "No Tumor", "Pituitary"]
check_folders = ["Data/Test/notumor", "data3/Testing/no tumor", "data5/Val/No Tumor"]

print("DEBUG: Auditing 'No Tumor' Label Consistency")
for folder in check_folders:
    if os.path.exists(folder):
        files = glob.glob(os.path.join(folder, "*.*"))[:10]
        correct = 0
        for f in files:
            img = Image.open(f).convert("RGB")
            tensor = transform(img).unsqueeze(0)
            with torch.no_grad():
                pred = torch.argmax(model(tensor), 1).item()
            if pred == 2: correct += 1
            else: print(f"  [WRONG] {os.path.basename(f)} -> predicted as {classes[pred]}")
        print(f"Folder {folder}: {correct}/{len(files)} Correct")
