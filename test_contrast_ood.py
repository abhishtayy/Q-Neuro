import numpy as np
from PIL import Image
import sys
sys.path.insert(0, '.')
from utils.ood_detector import compute_ood_score

# Simulate a contrast-enhanced MRI: mostly dark with a large bright white blob
img = np.zeros((224, 224), dtype=np.uint8)
img[40:180, 40:180] = 60   # brain tissue (grey)
img[80:140, 80:140] = 230  # large gadolinium-enhanced bright tumor region
img[100:120, 100:120] = 250  # ring enhancement core

pil = Image.fromarray(img).convert('RGB')
r = compute_ood_score(pil)
print("=== Simulated T1+Gd Contrast MRI ===")
print(f"  is_brain_mri : {r['is_brain_mri']}")
print(f"  confidence   : {r['confidence']}")
print(f"  dark_ratio   : {r['dark_ratio']}")
print(f"  bright_ratio : {r['bright_ratio']}")
print(f"  mean_intensity: {r['mean_intensity']}")
print(f"  reason       : {r['reason']}")
