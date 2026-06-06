import torchvision.transforms as transforms

def get_augmentations():
    """
    Returns aggressive data augmentations intended to eliminate out-of-distribution
    bias such as non-medical image artifacts in MRI scans (patient text, bright borders).
    """
    return transforms.Compose([
        # Light rotations (skulls are usually aligned but heads can tilt)
        transforms.RandomRotation(degrees=15),
        # Translations to prevent memorizing exact brain positions
        transforms.RandomAffine(degrees=5, translate=(0.05, 0.05), scale=(0.95, 1.05)),
        # Brightness and contrast tweaks mimicking different MRI machine calibrations
        transforms.ColorJitter(brightness=0.2, contrast=0.3),
        # Force crop to ensure we zoom past black borders occasionally during training
        transforms.RandomResizedCrop(size=224, scale=(0.85, 1.0)),
        transforms.ToTensor(),
        # Normalize with ImageNet stats (since ResNet backbone)
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

if __name__ == "__main__":
    t = get_augmentations()
    print("MRI Transform sequence initialized:")
    print(t)
