import torch
import torch.nn as nn
import torch.optim as optim
import os
import numpy as np
import random
from PIL import Image
from torch.utils.data import Dataset, DataLoader, random_split
from models.unet import UNet
import torchvision.transforms as transforms
import torchvision.transforms.functional as TF

class SegmentationDataset(Dataset):
    """
    Advanced Custom Dataset with integrated Data Augmentation 
    for High-Precision U-Net Topological Mapping.
    """
    def __init__(self, img_dir, label_dir, transform=None, augment=False):
        self.img_dir = img_dir
        self.label_dir = label_dir
        self.transform = transform
        self.augment = augment
        self.samples = [f for f in os.listdir(img_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_name = self.samples[idx]
        img_path = os.path.join(self.img_dir, img_name)
        label_name = os.path.splitext(img_name)[0] + ".txt"
        label_path = os.path.join(self.label_dir, label_name)
        
        image = Image.open(img_path).convert("RGB")
        target_size = (224, 224)
        image = image.resize(target_size)
        
        # Original Base Mask
        mask = np.zeros(target_size, dtype=np.float32)
        
        # Parse YOLO label and burn into the mask
        if os.path.exists(label_path):
            with open(label_path, 'r') as f:
                for line in f:
                    parts = list(map(float, line.strip().split()))
                    if len(parts) == 5:
                        _, x, y, w, h = parts
                        x1 = int((x - w/2) * target_size[0])
                        y1 = int((y - h/2) * target_size[1])
                        x2 = int((x + w/2) * target_size[0])
                        y2 = int((y + h/2) * target_size[1])
                        mask[max(0, y1):min(target_size[1], y2), max(0, x1):min(target_size[0], x2)] = 1.0
        
        # Convert to Tensors
        image_t = transforms.ToTensor()(image)
        mask_t = torch.from_numpy(mask).unsqueeze(0) # [1, 224, 224]

        # ── Advanced Co-Augmentation (Image & Mask synchronously) ──
        if self.augment:
            if random.random() > 0.5:
                image_t = TF.hflip(image_t)
                mask_t = TF.hflip(mask_t)
            if random.random() > 0.5:
                image_t = TF.vflip(image_t)
                mask_t = TF.vflip(mask_t)
                
            # Random slight rotations to prevent geometric overfitting
            angle = random.uniform(-15.0, 15.0)
            image_t = TF.rotate(image_t, angle)
            mask_t = TF.rotate(mask_t, angle)
            
            # Photometric Jitter (only on image) to build resilience to artifacting
            jitter = transforms.ColorJitter(brightness=0.1, contrast=0.1)
            image_t = jitter(image_t)

        if self.transform:
            image_t = self.transform(image_t)
            
        return image_t, mask_t


def dice_loss(pred, target, smooth=1.):
    """ Medical Standard Dice Coefficient Loss """
    pred = pred.contiguous()
    target = target.contiguous()    
    intersection = (pred * target).sum(dim=2).sum(dim=2)
    loss = (1 - ((2. * intersection + smooth) / (pred.sum(dim=2).sum(dim=2) + target.sum(dim=2).sum(dim=2) + smooth)))
    return loss.mean()

class FocalLoss(nn.Module):
    """ Penalizes the model heavily if it relies lazily on the background pixels """
    def __init__(self, alpha=0.8, gamma=2):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, inputs, targets):
        BCE_loss = nn.functional.binary_cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-BCE_loss)
        F_loss = self.alpha * (1-pt)**self.gamma * BCE_loss
        return F_loss.mean()

def train_unet_sequence():
    print("[SYSTEM] Initializing Advanced Topographical U-Net Training...")
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = UNet(in_channels=3, out_channels=1).to(device)
    
    normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    
    train_img_dir = r"dataset\images\train"
    train_label_dir = r"dataset\labels\train"
    
    if not os.path.exists(train_img_dir):
        print("[ERROR] dataset/images/train not found.")
        return
        
    full_dataset = SegmentationDataset(train_img_dir, train_label_dir, transform=normalize, augment=True)
    
    # Validation Split
    val_size = int(0.15 * len(full_dataset))
    train_size = len(full_dataset) - val_size
    train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])
    val_dataset.dataset.augment = False # Turn off aug for validation checking
    
    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False)
    
    # Advanced Optimizer parameters
    optimizer = optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-5)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', patience=3, factor=0.5)
    
    focal_criterion = FocalLoss(alpha=0.75, gamma=2.0)
    
    epochs = 40
    best_val_loss = float('inf')
    early_stop_patience = 8
    patience_ct = 0
    save_path = "unet_brain_tumor.pth"
    
    print(f"[SYSTEM] Dataset Split: {train_size} Train | {val_size} Validation")
    print(f"[SYSTEM] Hardware: {device} | Max Epochs: {epochs}")
    
    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        
        for images, masks in train_loader:
            images, masks = images.to(device), masks.to(device)
            
            optimizer.zero_grad()
            outputs = model(images)
            
            f_loss = focal_criterion(outputs, masks)
            d_loss = dice_loss(outputs, masks)
            loss = f_loss + d_loss
            
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
            
        avg_train_loss = train_loss / len(train_loader)
        
        # ── Validation Phase ──
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for images, masks in val_loader:
                images, masks = images.to(device), masks.to(device)
                outputs = model(images)
                
                f_loss = focal_criterion(outputs, masks)
                d_loss = dice_loss(outputs, masks)
                val_loss += (f_loss + d_loss).item()
                
        avg_val_loss = val_loss / len(val_loader)
        scheduler.step(avg_val_loss)
        
        print(f"Epoch [{epoch+1:02d}/{epochs}] | Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f} | LR: {optimizer.param_groups[0]['lr']}")
        
        # Automatic Checkpointing
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save(model.state_dict(), save_path)
            print(f" --> [SAVED] Breakthrough! New Optimal Weights Locked: {save_path}")
            patience_ct = 0
        else:
            patience_ct += 1
            if patience_ct >= early_stop_patience:
                print(f"\n[SYSTEM] Early Stopping triggered. No improvement for {early_stop_patience} epochs.")
                print(f"[SYSTEM] Best Validation Loss Secured: {best_val_loss:.4f}")
                break

if __name__ == "__main__":
    train_unet_sequence()
