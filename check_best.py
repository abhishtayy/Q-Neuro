import torch
ckpt = torch.load("hybrid_mri_model_best.pth", map_location="cpu")
print(f"Best Val Accuracy : {ckpt['val_acc']:.2f}%")
print(f"Epoch             : {ckpt['epoch']}")
print(f"Classes           : {ckpt['class_names']}")
