"""
Out-of-Distribution (OOD) Detector for Brain MRI Classifier
============================================================
Detects when the uploaded image is NOT a brain MRI scan.
Brain MRIs have very specific characteristics:
  - Dark background (high % of near-black pixels)
  - Single bright region (brain tissue)
  - Relatively uniform grey-white contrast
  - Aspect ratio close to 1:1 (usually square or slightly rectangular)

Chest X-rays / CT scans are different:
  - Much larger bright region (lungs are huge)
  - Often portrait/landscape orientation
  - Different grey-level distribution

Natural photos / screenshots:
  - Colorful (high color saturation)
  - No dark background dominance
"""

import numpy as np
from PIL import Image


def compute_ood_score(pil_img) -> dict:
    """
    Returns a dict with:
      - is_brain_mri: bool — True if image looks like a brain MRI
      - confidence: float 0..1 — confidence it IS a brain MRI
      - reason: str — human readable rejection reason
    """
    img_rgb = pil_img.convert("RGB").resize((224, 224))
    img_gray = pil_img.convert("L").resize((224, 224))
    
    arr_rgb  = np.array(img_rgb, dtype=np.float32)
    arr_gray = np.array(img_gray, dtype=np.float32)
    
    # ── Feature 1: Dark background ratio ──────────────────────────────
    # Brain MRIs: typically 40-80% of pixels are very dark (background)
    dark_ratio = float(np.mean(arr_gray < 30))  # fraction of near-black pixels
    
    # ── Feature 2: Color saturation ───────────────────────────────────
    # Brain MRIs are greyscale → R≈G≈B for every pixel
    r, g, b = arr_rgb[:,:,0], arr_rgb[:,:,1], arr_rgb[:,:,2]
    color_diff = float(np.mean(np.abs(r.astype(np.float32) - g.astype(np.float32)) +
                               np.abs(g.astype(np.float32) - b.astype(np.float32)) +
                               np.abs(r.astype(np.float32) - b.astype(np.float32))))
    # Lower = more greyscale (more brain-MRI-like)
    is_greyscale = color_diff < 25.0  # allow slight JPEG color fringing
    
    # ── Feature 3: Bright region (tissue) coverage ─────────────────
    # NOTE: Contrast-enhanced MRI (T1+Gd) scans have bright white regions
    # from gadolinium enhancement. Threshold must be 220 (not 180) to avoid
    # falsely rejecting valid clinical contrast scans.
    bright_ratio = float(np.mean(arr_gray > 220))  # only true overexposure
    mid_ratio    = float(np.mean((arr_gray >= 30) & (arr_gray <= 220)))  # mid-tone
    
    # ── Feature 4: Mean intensity & std ───────────────────────────────
    mean_intensity = float(np.mean(arr_gray))
    std_intensity  = float(np.std(arr_gray))
    
    # ── Decision logic ─────────────────────────────────────────────────
    # Brain MRI profile:
    #   - greyscale (no color)
    #   - dark_ratio typically 0.20 – 0.90  (contrast scans have less dark bg)
    #   - mean_intensity typically 20 – 160  (contrast scans are brighter)
    #   - std_intensity typically 40 – 120 (high contrast)
    #   - bright_ratio < 0.70 (gadolinium scans can have large bright regions)
    
    reasons = []
    score = 1.0  # start as "probably brain MRI"
    
    if not is_greyscale:
        score -= 0.80
        reasons.append(f"Image is colorful (color_diff={color_diff:.1f}). Brain MRIs are greyscale.")
    
    if dark_ratio < 0.10:
        score -= 0.35
        reasons.append(f"Too little dark background ({dark_ratio*100:.1f}%). Chest X-rays / natural photos detected.")
    
    if dark_ratio > 0.95:
        score -= 0.30
        reasons.append(f"Image is almost entirely black ({dark_ratio*100:.1f}%). Not a valid scan.")
    
    # Raised from 0.50 → 0.70: contrast-enhanced MRI (T1+Gd) has large
    # bright white gadolinium regions — these are valid brain scans.
    if bright_ratio > 0.70:
        score -= 0.40
        reasons.append(f"Too many saturated-white pixels ({bright_ratio*100:.1f}%). Possibly over-exposed or not MRI.")
    
    if mean_intensity > 210:
        score -= 0.40
        reasons.append(f"Image too bright (mean={mean_intensity:.0f}). Not a typical MRI.")
    
    if mean_intensity < 10:
        score -= 0.50
        reasons.append(f"Image nearly completely black (mean={mean_intensity:.0f}). Invalid scan.")
    
    if std_intensity < 20:
        score -= 0.35
        reasons.append(f"Very low contrast (std={std_intensity:.0f}). Not a diagnostic scan.")
    
    score = float(np.clip(score, 0.0, 1.0))
    is_brain_mri = score >= 0.40  # threshold
    
    return {
        "is_brain_mri": is_brain_mri,
        "confidence": round(score, 3),
        "dark_ratio": round(dark_ratio, 3),
        "bright_ratio": round(bright_ratio, 3),
        "is_greyscale": is_greyscale,
        "mean_intensity": round(mean_intensity, 1),
        "std_intensity": round(std_intensity, 1),
        "reason": "; ".join(reasons) if reasons else "Image passed all brain MRI checks.",
    }


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Usage: python ood_detector.py <image_path>")
        sys.exit(1)
    img = Image.open(sys.argv[1])
    result = compute_ood_score(img)
    print(result)
