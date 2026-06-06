"""
Brain Region Atlas — Q-Neuro
Maps Grad-CAM center-of-mass (x, y) in normalised [-1, 1] space
to an anatomical region label.

Coordinate system (same as Three.js twin):
  x: left(-1) → right(+1)   (patient's left is image right on axial)
  y: bottom(-1) → top(+1)

9-zone axial atlas  (primary zones):
  ┌───────────────────────────────┐
  │  Frontal (L)  │ Frontal (C)  │ Frontal (R)   │  y > 0.30
  ├───────────────┼──────────────┼───────────────┤
  │  Temporal(L)  │ Central(C)   │ Temporal(R)   │  -0.30 ≤ y ≤ 0.30
  ├───────────────┼──────────────┼───────────────┤
  │  Occipital(L) │ Occipital(C) │ Occipital(R)  │  y < -0.30
  └───────────────────────────────┘
     x < -0.30       mid           x > 0.30

Additional landmark checks (override grid):
  • Pituitary region  : x ∈ (-0.15, 0.15)  y ∈ (-0.55, -0.25)   → Sellar / Pituitary Fossa
  • Brainstem         : x ∈ (-0.20, 0.20)  y ∈ (-0.85, -0.55)   → Brainstem / Cerebellum
  • Corpus callosum   : x ∈ (-0.18, 0.18)  y ∈ ( 0.10,  0.55)   → Corpus Callosum / Periventricular
"""

from __future__ import annotations

# ── Primary 3×3 atlas grid ──────────────────────────────────────────
_GRID = {
    # (col, row): label
    ("left",   "superior"):  "Left Frontal Lobe",
    ("center", "superior"):  "Frontal / Prefrontal Cortex",
    ("right",  "superior"):  "Right Frontal Lobe",

    ("left",   "middle"):    "Left Temporal Lobe",
    ("center", "middle"):    "Central / Parietal Region",
    ("right",  "middle"):    "Right Temporal Lobe",

    ("left",   "inferior"):  "Left Occipital / Cerebellum",
    ("center", "inferior"):  "Occipital / Infratentorial",
    ("right",  "inferior"):  "Right Occipital / Cerebellum",
}

# ── Fine-grained landmark overrides (checked first) ─────────────────
_LANDMARKS = [
    # (x_min, x_max, y_min, y_max, label, confidence_tag)
    (-0.15,  0.15, -0.55, -0.25, "Sellar Region / Pituitary Fossa",   "pituitary"),
    (-0.20,  0.20, -0.85, -0.55, "Brainstem / Cerebellum",            "posterior-fossa"),
    (-0.18,  0.18,  0.10,  0.55, "Corpus Callosum / Periventricular", "midline"),
    (-0.30,  0.30,  0.55,  1.00, "Superior Frontal / Vertex",         "vertex"),
]


def map_to_brain_region(com_x: float, com_y: float) -> dict:
    """
    Parameters
    ----------
    com_x, com_y : float
        Normalised Grad-CAM center-of-mass in [-1, 1].

    Returns
    -------
    dict with keys:
        region       : str   anatomical label
        zone         : str   coarse zone (frontal/temporal/occipital/central)
        laterality   : str   Left / Right / Midline
        confidence   : str   landmark / grid
    """
    # 1. Check fine-grained landmarks first
    for (xmn, xmx, ymn, ymx, label, tag) in _LANDMARKS:
        if xmn <= com_x <= xmx and ymn <= com_y <= ymx:
            lat = "Midline"
            zone = tag
            return {
                "region":     label,
                "zone":       zone,
                "laterality": lat,
                "confidence": "landmark",
            }

    # 2. Fall back to 3×3 grid
    col = "left" if com_x < -0.30 else ("right" if com_x > 0.30 else "center")
    row = "superior" if com_y > 0.30 else ("inferior" if com_y < -0.30 else "middle")

    region = _GRID[(col, row)]

    laterality = "Left" if col == "left" else ("Right" if col == "right" else "Midline")
    zone_map = {
        "superior": "frontal",
        "middle":   "temporal-parietal",
        "inferior": "occipital-cerebellar",
    }

    return {
        "region":     region,
        "zone":       zone_map[row],
        "laterality": laterality,
        "confidence": "grid",
    }
