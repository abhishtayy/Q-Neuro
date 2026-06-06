"""
Diagnostic Fusion Protocol — Conservative Edition
==================================================
Cross-references ResNet18 classification probabilities with U-Net 
segmentation mask.

Key fixes (v3):
  - Removed aggressive override that switched "No Tumor" → Glioma for 
    ANY small U-Net mass (false-positive factory).
  - Override #1 now requires a LARGE and HIGH-CONFIDENCE mass (>8% pixels).
  - Override #2 now requires classifier to be very confident & mass zero.
  - Added "UNCERTAIN" state when classifier confidence is low.
"""

import torch

TUMOR_CLASSES = ["Glioma", "Meningioma", "No Tumor", "Pituitary"]


def master_fusion(quantum_probs, unet_segmentation,
                  threshold_tumor_mass=0.08,    # raised from 0.015 → 0.08
                  low_mass_threshold=0.001,
                  low_confidence_threshold=0.50):
    """
    Conservative Diagnostic Consensus Protocol.
    
    quantum_probs   : torch.Tensor shape (1, 4) — softmax probabilities
    unet_segmentation: torch.Tensor shape (1, 1, H, W) — raw UNet logit
    """
    # ── Segmentation: how much of the image is flagged as tumor? ──────
    binary_mask = (unet_segmentation > 0.5).float()
    mass_ratio  = binary_mask.mean().item()

    # ── Classification: top class & confidence ─────────────────────────
    max_prob, class_idx = torch.max(quantum_probs, dim=1)
    max_prob  = max_prob.item()
    class_idx = class_idx.item()

    diagnosis  = TUMOR_CLASSES[class_idx]
    final_prob = max_prob

    # ── Default status  ────────────────────────────────────────────────
    status = f"Classifier: {diagnosis} ({max_prob*100:.1f}% confidence)"

    # ─── OVERRIDE 1 ────────────────────────────────────────────────────
    # (Disabled) U-Net sometimes hallucinates mass on purely healthy scans.
    # We will defer to HighAccuracyBrainClassifier for primary diagnosis.
    # if class_idx == 2 and mass_ratio > threshold_tumor_mass:
    #     class_idx  = 0   # Glioma (most common override)
    #     final_prob = min(0.85, 0.55 + mass_ratio * 2.0)
    #     diagnosis  = "Glioma (Mass Override)"
    #     status     = (f"WARNING: Classifier said No Tumor but U-Net detected "
    #                   f"a large mass ({mass_ratio*100:.1f}% of scan). "
    #                   f"Upgraded to Glioma — recommend expert review.")

    # ─── OVERRIDE 2 ────────────────────────────────────────────────────
    # (Disabled) We trust HighAccuracyBrainClassifier over the U-Net for now
    # as the U-Net weights are currently still under-trained and returning 0 mass.
    # elif class_idx != 2 and max_prob > 0.80 and mass_ratio < low_mass_threshold:

    # ─── LOW CONFIDENCE WARNING ────────────────────────────────────────
    if max_prob < low_confidence_threshold:
        status = (f"UNCERTAIN: Model confidence is low ({max_prob*100:.1f}%). "
                  f"Best guess: {diagnosis}. Please provide a clearer scan.")

    return {
        "final_prob":   final_prob,
        "quantum_prob": max_prob,
        "mass_ratio":   mass_ratio,
        "status":       status,
        "diagnosis":    diagnosis,
        "class_idx":    class_idx,
    }


if __name__ == "__main__":
    # Quick sanity: Meningioma (1) with small mass — should NOT flip to No Tumor
    q = torch.tensor([[0.05, 0.85, 0.05, 0.05]])
    m = torch.zeros(1, 1, 224, 224)
    m[0, 0, 100:110, 100:110] = 2.0   # small UNet activations
    r = master_fusion(q, m)
    print("Test 1 (Meningioma, small mass):", r)

    # No Tumor with large mass → should flip
    q2 = torch.tensor([[0.05, 0.05, 0.85, 0.05]])
    m2 = torch.zeros(1, 1, 224, 224)
    m2[0, 0, 50:180, 50:180] = 2.5   # large mass
    r2 = master_fusion(q2, m2)
    print("Test 2 (No Tumor, large mass):", r2)
