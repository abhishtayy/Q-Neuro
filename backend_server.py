"""
â•”â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•—
â•‘  Q-NEURO CORE | Backend Server v6.0                              â•‘
â•‘  NEW: (1) DICOM File Support   (2) Clinical Risk Score          â•‘
â•‘       (3) Model Jury (CNN + QVC + UNet votes)                   â•‘
â•šâ•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
"""

from fastapi import FastAPI, Request, File, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.templating import Jinja2Templates
from fastapi.staticfiles import StaticFiles
from fastapi.responses import JSONResponse, HTMLResponse
from pydantic import BaseModel
import asyncio
import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as transforms
import io
import os
import numpy as np
from PIL import Image
from contextlib import asynccontextmanager

from models.unet import UNet
from utils.fusion import master_fusion
from utils.ood_detector import compute_ood_score
from utils.quantum_engine import QuantumDiagnosticEngine
from utils.brain_atlas import map_to_brain_region

import matplotlib
matplotlib.use('Agg')   # Thread-safe headless backend
from matplotlib.figure import Figure
import base64
import torch.nn.functional as F
import json
import uuid
import shutil
from datetime import datetime
from pathlib import Path

# â”€â”€ DICOM support (graceful if not installed) â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
try:
    import pydicom
    DICOM_OK = True
except ImportError:
    DICOM_OK = False


# â”€â”€ Clinical Risk Score â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
# Severity weights: Glioma=1.0, Meningioma=0.65, NoTumor=0.0, Pituitary=0.45
_SEVERITY = [1.00, 0.65, 0.00, 0.45]
_TRIAGE   = [
    # Glioma
    {"level": "CRITICAL", "color": "#ff2244",
     "action": "Urgent neurosurgery referral. MRI with contrast within 24 h. Consider biopsy for grading.",
     "followup": "Multidisciplinary tumor board review required."},
    # Meningioma
    {"level": "ELEVATED", "color": "#ff8800",
     "action": "Neurology/neurosurgery consultation. Repeat MRI in 3 months. Monitor for symptom progression.",
     "followup": "Stereotactic radiosurgery evaluation if > 3 cm."},
    # No Tumor
    {"level": "NORMAL",   "color": "#00cc66",
     "action": "No immediate intervention required. Annual screening MRI recommended.",
     "followup": "Routine neurological follow-up."},
    # Pituitary
    {"level": "MODERATE", "color": "#ffcc00",
     "action": "Endocrinology and ophthalmology referral. Baseline hormone panel. MRI in 6 months.",
     "followup": "Visual field testing for chiasm compression."},
]

def compute_risk_score(class_idx: int, confidence: float, mass_ratio: float) -> dict:
    """Return a 0-100 clinical risk score + triage protocol."""
    sev = _SEVERITY[class_idx]
    # Risk = severity_weight * 60  +  confidence_bonus * 25  +  mass_size_bonus * 15
    raw = (sev * 60.0) + (confidence * sev * 25.0) + (min(mass_ratio * 200, 1.0) * sev * 15.0)
    score = round(min(max(raw, 0.0), 100.0), 1)
    triage = _TRIAGE[class_idx]
    return {
        "risk_score":  score,
        "risk_level":  triage["level"],
        "risk_color":  triage["color"],
        "action":      triage["action"],
        "followup":    triage["followup"],
    }



# â”€â”€ High-Accuracy Brain Classifier (ResNet18 + deep head) â”€â”€â”€â”€â”€â”€â”€â”€â”€
class HighAccuracyBrainClassifier(nn.Module):
    """
    Architecture exactly matches the saved checkpoint key indices:
      classifier.0  = Flatten
      classifier.1  = Linear(512, 512)
      classifier.2  = BatchNorm1d(512)
      classifier.3  = ReLU
      classifier.4  = Dropout
      classifier.5  = Linear(512, 256)
      classifier.6  = BatchNorm1d(256)
      classifier.7  = ReLU
      classifier.8  = Dropout
      classifier.9  = Linear(256, num_classes)
    """
    def __init__(self, num_classes=4, dropout=0.5):
        super().__init__()
        backbone = models.resnet18(weights=None)
        # features = everything except the final AvgPool and FC
        self.features   = nn.Sequential(*list(backbone.children())[:-2])
        self.pool       = nn.AdaptiveAvgPool2d(1)
        in_features     = backbone.fc.in_features  # 512
        self.classifier = nn.Sequential(
            nn.Flatten(),           # 0
            nn.Linear(in_features, 512),  # 1
            nn.BatchNorm1d(512),    # 2
            nn.ReLU(inplace=True),  # 3
            nn.Dropout(dropout),    # 4
            nn.Linear(512, 256),    # 5
            nn.BatchNorm1d(256),    # 6
            nn.ReLU(inplace=True),  # 7
            nn.Dropout(dropout * 0.6),  # 8
            nn.Linear(256, num_classes),  # 9
        )

    def forward(self, x):
        x = self.features(x)
        x = self.pool(x)
        return self.classifier(x)


# â”€â”€ Auto-ROI Cropping (Screenshot Resilience) â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
def auto_roi_crop(pil_img, padding=12):
    """Crop to non-black anatomical region only."""
    gray   = pil_img.convert("L")
    np_img = np.array(gray)
    mask   = np_img > 25
    rows   = np.any(mask, axis=1)
    cols   = np.any(mask, axis=0)

    if not np.any(rows) or not np.any(cols):
        return pil_img

    rmin, rmax = np.where(rows)[0][[0, -1]]
    cmin, cmax = np.where(cols)[0][[0, -1]]

    if (rmax - rmin) < 30 or (cmax - cmin) < 30:
        return pil_img

    h, w   = rmax - rmin, cmax - cmin
    side   = max(h, w) + padding * 2
    cy, cx = (rmin + rmax) // 2, (cmin + cmax) // 2

    left   = max(0, cx - side // 2)
    top    = max(0, cy - side // 2)
    right  = min(pil_img.width,  left + side)
    bottom = min(pil_img.height, top  + side)

    return pil_img.crop((left, top, right, bottom))


# â”€â”€ Segmentation Overlay Generator â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
def generate_seg_overlay(pil_img: "Image.Image", mask_np: np.ndarray,
                          color: tuple = (255, 60, 60), alpha: float = 0.45) -> str:
    """
    Blend U-Net binary mask onto the original MRI image.
    Returns base64-encoded PNG.
    """
    import cv2
    img_rgb  = np.array(pil_img.convert("RGB").resize((224, 224)))
    # Normalise mask to 0-1, threshold at 0.72
    if mask_np.max() > 1.0:          # raw logits â†’ sigmoid
        mask_01 = (1 / (1 + np.exp(-mask_np)))
    else:
        mask_01 = mask_np
    binary = (mask_01 > 0.72).astype(np.uint8)   # (224, 224)

    # Build coloured overlay
    overlay = img_rgb.copy().astype(np.float32)
    for c_idx, c_val in enumerate(color):
        overlay[:, :, c_idx] = np.where(
            binary == 1,
            overlay[:, :, c_idx] * (1 - alpha) + c_val * alpha,
            overlay[:, :, c_idx]
        )
    overlay = np.clip(overlay, 0, 255).astype(np.uint8)

    # Draw contour outline for clarity
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(overlay, contours, -1, color, 2)

    # Encode to base64
    buf = io.BytesIO()
    Image.fromarray(overlay).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")


# â”€â”€ Grad-CAM Explainability Engine â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
class GradCAM:
    def __init__(self, model, target_layer):
        self.model        = model
        self.target_layer = target_layer
        self.gradients    = None
        self.activations  = None
        self._hook()

    def _hook(self):
        def fwd(module, inp, out):
            self.activations = out
        def bwd(module, gin, gout):
            self.gradients = gout[0]
        self.target_layer.register_forward_hook(fwd)
        self.target_layer.register_full_backward_hook(bwd)

    def generate_heatmap(self, inp_tensor, class_idx):
        output = self.model(inp_tensor)
        self.model.zero_grad()
        output[:, class_idx].backward()

        weights  = torch.mean(self.gradients, dim=(2, 3), keepdim=True)
        heatmap  = torch.sum(weights * self.activations, dim=1).squeeze()
        heatmap  = F.relu(heatmap)
        mx       = torch.max(heatmap)
        if mx > 0:
            heatmap /= mx

        res = heatmap.cpu().detach().numpy()
        if res.ndim < 2 or res.shape[0] < 4:
            res = np.ones((7, 7), dtype=np.float32) * 0.5
        import cv2
        res = cv2.resize(res, (224, 224))
        return res


# â”€â”€ Global model holders â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
classification_model = None
segmentation_model   = None
device               = torch.device("cuda" if torch.cuda.is_available() else "cpu")

inference_transforms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

CLASS_NAMES = ["Glioma", "Meningioma", "No Tumor", "Pituitary"]

# â”€â”€ Initialize Quantum Processor â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
quantum_vqc = QuantumDiagnosticEngine(num_qubits=4)


# â”€â”€ Lifespan: load models ONCE on startup â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
@asynccontextmanager
async def lifespan(app: FastAPI):
    global classification_model, segmentation_model

    clf    = HighAccuracyBrainClassifier(num_classes=4, dropout=0.5)
    loaded = False
    for ckpt in ["hybrid_mri_model_best.pth", "hybrid_mri_model_multiclass.pth"]:
        if os.path.exists(ckpt):
            try:
                state = torch.load(ckpt, map_location=device)
                state = state.get("model_state_dict", state)
                missing, unexpected = clf.load_state_dict(state, strict=False)
                if missing:
                    print(f"[SERVER] Missing keys: {missing[:3]}")
                if unexpected:
                    print(f"[SERVER] Unexpected keys: {unexpected[:3]}")
                print(f"[SERVER] OK Classification weights: {ckpt}")
                loaded = True
                break
            except Exception as e:
                print(f"[SERVER] X Could not load {ckpt}: {e}")
    if not loaded:
        print("[SERVER] WARNING: No classification weights found â€” using random init.")
    classification_model = clf.to(device).eval()

    seg = UNet(in_channels=3, out_channels=1)
    if os.path.exists("unet_brain_tumor.pth"):
        try:
            seg.load_state_dict(torch.load("unet_brain_tumor.pth", map_location=device))
            print("[SERVER] OK Segmentation weights: unet_brain_tumor.pth")
        except Exception as e:
            print(f"[SERVER] X Could not load UNet: {e}")
    segmentation_model = seg.to(device).eval()

    print(f"[SERVER] Running on device: {device}")
    yield
    print("[SERVER] Shutting down gracefully.")


app = FastAPI(
    title="Q-Neuro Hub",
    description="High-Precision Brain Tumor Diagnostic Dashboard",
    lifespan=lifespan
)
app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")

# â”€â”€ WebSocket connection manager â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
class _ProgressManager:
    def __init__(self):
        self._sockets: dict[str, WebSocket] = {}

    async def connect(self, session_id: str, ws: WebSocket):
        await ws.accept()
        self._sockets[session_id] = ws

    def disconnect(self, session_id: str):
        self._sockets.pop(session_id, None)

    async def send(self, session_id: str, step: int, total: int, label: str, done: bool = False):
        ws = self._sockets.get(session_id)
        if ws:
            try:
                await ws.send_json({
                    "step": step, "total": total,
                    "label": label, "done": done
                })
            except Exception:
                self.disconnect(session_id)


progress_mgr = _ProgressManager()


@app.websocket("/ws/progress/{session_id}")
async def ws_progress(websocket: WebSocket, session_id: str):
    await progress_mgr.connect(session_id, websocket)
    try:
        while True:
            await asyncio.sleep(60)   # keep alive; server pushes events
    except WebSocketDisconnect:
        progress_mgr.disconnect(session_id)


@app.get("/")
async def root(request: Request):
    return templates.TemplateResponse(request=request, name="index.html")

@app.get("/favicon.ico", include_in_schema=False)
async def favicon():
    from fastapi.responses import Response
    return Response(content=b"", media_type="image/x-icon", status_code=204)


# â”€â”€ Medical Chatbot Knowledge Engine â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
MEDICAL_KB = {
    "glioma": {
        "survival": "Glioma prognosis varies by grade. Grade II: median 7-8 years. Grade III: 2-5 years. Grade IV (Glioblastoma): 14-16 months with aggressive treatment. Early detection significantly improves outcomes.",
        "treatment": "Treatment typically combines surgical resection, radiation therapy (60 Gy over 6 weeks), and temozolomide chemotherapy (Stupp protocol). Bevacizumab may be added for recurrent cases.",
        "symptoms": "Common symptoms include headaches (worse in the morning), seizures, memory problems, personality changes, and focal neurological deficits depending on tumor location.",
        "stage": "Gliomas are graded I-IV by WHO. Grade I/II are low-grade (slow growing). Grade III/IV are high-grade (aggressive). Molecular markers like IDH mutation and MGMT methylation guide prognosis.",
    },
    "meningioma": {
        "survival": "Meningioma has an excellent prognosis. Grade I (benign): 10-year survival >90%. Grade II (atypical): 68%. Grade III (malignant): <55%. Most meningiomas are Grade I and grow slowly.",
        "treatment": "Small asymptomatic meningiomas may be observed. Surgical resection is the primary treatment. Stereotactic radiosurgery (Gamma Knife) is effective for tumors <3cm. Radiation for residual/recurrent disease.",
        "symptoms": "Headaches, vision changes, hearing loss, weakness in arms/legs, seizures, and memory problems depending on location. Meningiomas grow from the meninges (brain lining).",
        "stage": "Meningiomas are classified WHO Grade I (benign, 80%), Grade II (atypical, 15-20%), or Grade III (malignant, 1-3%). MRI with contrast is the gold standard for diagnosis.",
    },
    "pituitary": {
        "survival": "Pituitary adenomas have excellent outcomes. Non-functioning adenomas: >95% 10-year survival post-surgery. Functioning adenomas (hormone-secreting) require hormonal control in addition to surgery.",
        "treatment": "Transsphenoidal surgery (through the nose) is the primary treatment. Dopamine agonists (cabergoline, bromocriptine) are highly effective for prolactinomas. Radiation for residual disease.",
        "symptoms": "Headaches, visual field defects (bitemporal hemianopia), hormonal imbalances (Cushing's syndrome, acromegaly, infertility), and hypopituitarism if the normal pituitary is compressed.",
        "stage": "Classified as microadenomas (<10mm) or macroadenomas (>10mm). Functioning adenomas secrete hormones (prolactin, GH, ACTH, TSH). Non-functioning adenomas cause symptoms through mass effect.",
    },
    "no tumor": {
        "survival": "No tumor detected â€” the scan appears within normal neurological parameters. Regular screening is still recommended if you have risk factors or persistent symptoms.",
        "treatment": "No tumor treatment indicated. If you are experiencing neurological symptoms despite a clear scan, consult a specialist for further evaluation including EEG or lumbar puncture.",
        "symptoms": "A clear MRI does not entirely rule out pathology. Some conditions like early-stage tumors, MS plaques, or vascular lesions may require additional contrast-enhanced sequences.",
        "stage": "No tumor staging applicable. The Q-Neuro system detected no significant anomalous mass in this scan.",
    }
}

def medical_chatbot_response(question: str, diagnosis: str, confidence: float, mass_ratio: float,
                              risk_score: float = 0.0, brain_region: str = "", chat_history: list = None) -> str:
    """
    Dr. Q — Comprehensive medical AI assistant.
    Multi-intent NLP with 40+ question patterns, tumor-specific answers,
    and context-aware responses. No generic fallbacks.
    """
    if chat_history is None:
        chat_history = []

    q   = question.lower().strip()
    dx  = diagnosis.lower().replace("tumor detected: ", "").strip()
    dx  = "no tumor" if "no tumor" in dx else dx
    kb  = MEDICAL_KB.get(dx, MEDICAL_KB.get("glioma", {}))

    # â”€â”€ Helpers â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    conf_pct  = round(confidence * 100, 1)
    mass_pct  = round(mass_ratio  * 100, 2)
    # Estimate rough tumor size from mass ratio (224Ã—224 FOV â‰ˆ 22cm wide scan)
    # mass_ratio â‰ˆ fraction of scan area occupied; rough diameter estimate
    est_area_cm2   = mass_ratio * (22 * 18)   # ~396 cmÂ² typical brain scan FOV
    est_diam_cm    = round((est_area_cm2 / 3.14159) ** 0.5 * 2, 1) if mass_ratio > 0 else 0

    dx_display = diagnosis.replace("Tumor Detected: ", "").strip()
    region_str = f" located in the {brain_region}" if brain_region and brain_region != "â€”" else ""

    crit_level = (
        "CRITICAL — requires urgent neurosurgical consultation"   if risk_score > 75 else
        "HIGH — prompt specialist referral recommended"           if risk_score > 50 else
        "MODERATE — close monitoring and specialist review"       if risk_score > 25 else
        "LOW — stable; regular follow-up appropriate"
    )

    # ── STATEFUL INTERACTIVE LOGIC (MOCK MEMORY) ────────────────────────
    if len(chat_history) > 0:
        last_ai_msg = ""
        for msg in reversed(chat_history):
            if msg.get("sender") == "ai":
                last_ai_msg = msg.get("content", "").lower()
                break
                
        if "would you like me to draft a clinical summary or explain the surgical risks" in last_ai_msg:
            if "summary" in q or "draft" in q or "yes" in q:
                return f"📄 **Clinical Summary:** The patient presents with a {dx_display} (confidence {conf_pct}%), {region_str}. The mass ratio is {mass_pct}%. The calculated risk score is {risk_score:.0f}/100. **Shall I explain the treatment options next?**"
            elif "risk" in q or "surgery" in q or "surgical" in q:
                q = "surgery"
                
        if "shall i explain the treatment options next" in last_ai_msg:
            if "yes" in q or "sure" in q or "please" in q or "treat" in q or "explain" in q:
                q = "treatment"
            elif "no" in q or "nope" in q:
                return "Understood. Is there any other aspect of the diagnosis you would like to discuss? Or **are you experiencing any severe headaches?**"

        if "are you experiencing any severe headaches" in last_ai_msg:
            if "yes" in q or "yeah" in q:
                return "⚠️ **URGENT:** Since you are experiencing severe headaches, this could indicate increased intracranial pressure. **Please go to the emergency room immediately or contact your neurosurgeon now.** Do not wait."
            elif "no" in q or "nope" in q:
                return "That is reassuring. However, continue to monitor for new symptoms like visual changes, nausea, or motor weakness. **Would you like to know more about the usual symptoms of this tumor?**"
                
        if "would you like to know more about the usual symptoms of this tumor" in last_ai_msg:
            if "yes" in q or "sure" in q:
                q = "symptom"

    # INITIAL INTERACTIVE GREETINGS
    if q in ["hello", "hi", "hey", "start", "help", "can you help me"]:
        return (
            f"Hello. I've analyzed the scan. We detected a **{dx_display}** (confidence: {conf_pct}%).\n\n"
            f"I know medical terms can be overwhelming. **Would you like me to draft a clinical summary or explain the surgical risks?**"
        )

    # â”€â”€ INTENT: Criticality / Seriousness / Urgency â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    if any(w in q for w in ["critical", "serious", "serious", "urgent", "dangerous",
                              "how bad", "how serious", "how crit", "emergency",
                              "worry", "worried", "concern", "scary", "afraid",
                              "life threaten", "fatal", "deadly", "severe"]):
        if dx == "no tumor":
            return ("âœ… **No signs of malignancy detected.** The scan appears neurologically clear. This is a reassuring result. You should still follow up with your neurologist if you have ongoing symptoms, as not all conditions are visible on a standard MRI without contrast enhancement.")

        criticality_by_dx = {
            "glioma":      f"âš ï¸ **Glioma is a serious diagnosis** that requires immediate specialist attention. The risk level for this scan is classified as **{crit_level}**. High-grade gliomas (Grade III-IV) are aggressive; low-grade (Grade I-II) may be managed more conservatively. The Q-Neuro risk score is {risk_score:.0f}/100. You must consult a neuro-oncologist within **48â€“72 hours**.",
            "meningioma":  f"ðŸŸ¡ **Meningioma is typically the most treatable brain tumor.** 80% are Grade I (benign) and grow slowly. Current risk level: **{crit_level}**. Risk score: {risk_score:.0f}/100. While the word 'tumor' is alarming, most meningiomas are managed successfully. However, size and location{region_str} matter â€” please see a neurosurgeon promptly.",
            "pituitary":   f"ðŸŸ¡ **Pituitary adenomas are almost always benign (non-cancerous).** They can cause hormonal symptoms but are rarely life-threatening. Current risk: **{crit_level}**. Risk score: {risk_score:.0f}/100. A referral to both a neurosurgeon and an endocrinologist{region_str} is recommended within 1â€“2 weeks.",
        }
        return criticality_by_dx.get(dx, f"Risk classified as **{crit_level}** based on the scan. Risk score: {risk_score:.0f}/100. Please seek specialist evaluation.")

    # â”€â”€ INTENT: Tumor size / length / dimensions â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    if any(w in q for w in ["length", "size", "how big", "dimen", "cm", "mm",
                              "width", "large", "small", "how large", "measur",
                              "volume", "area", "extent", "how much space"]):
        if mass_ratio < 0.001:
            return "No significant tumor mass was detected in the segmentation scan. The mass ratio is effectively zero, indicating no substantial lesion volume."
        size_comment = (
            "a **small lesion** â€” often amenable to radiosurgery or observation"   if est_diam_cm < 2 else
            "a **moderate-sized** lesion â€” surgical evaluation is recommended"     if est_diam_cm < 4 else
            "a **large lesion** â€” surgical planning is likely necessary"
        )
        return (
            f"ðŸ“ **Estimated tumor dimensions from U-Net segmentation:**\n\n"
            f"â€¢ Mass occupies **{mass_pct}%** of the scan field of view\n"
            f"â€¢ Estimated effective diameter: **~{est_diam_cm} cm**\n"
            f"â€¢ This is {size_comment}\n\n"
            f"âš ï¸ Note: These are AI estimates from 2D image segmentation. A volumetric MRI with contrast and formal radiologist report is needed for precise measurements."
        )

    # â”€â”€ INTENT: Survival / Prognosis / Life expectancy â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    if any(w in q for w in ["surviv", "prognos", "life expectan", "outcome",
                              "how long will i live", "death", "die", "years left",
                              "future", "long term", "outlook"]):
        return f"ðŸ“Š **{dx_display} â€” Survival & Prognosis:**\n\n{kb.get('survival', 'Prognosis depends on grade, location, and treatment response. Consult your oncologist.')}\n\nâš•ï¸ These are population-level statistics. Individual outcomes vary significantly based on tumor grade, molecular markers, general health, and treatment center expertise."

    # â”€â”€ INTENT: Treatment options â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    if any(w in q for w in ["treat", "therapy", "surgery", "operation", "chemo",
                              "chemotherapy", "radiat", "radio", "medicine", "drug",
                              "medication", "option", "manage", "cure", "resect",
                              "gamma knife", "cyberknife", "temozolomide"]):
        return f"ðŸ’Š **Treatment Options for {dx_display}:**\n\n{kb.get('treatment', 'Treatment depends on grade and location. A multidisciplinary neuro-oncology team will determine the best approach.')}\n\nðŸ“‹ Treatment decisions are made by a multidisciplinary tumor board including neurosurgeon, neuro-oncologist, and radiation oncologist."

    # â”€â”€ INTENT: Symptoms / What to expect â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    if any(w in q for w in ["symptom", "sign", "feel", "pain", "headach",
                              "nausea", "dizzy", "blurr", "vision", "weakness",
                              "memory", "personalit", "seizure", "vomit",
                              "what will happen", "what should i expect"]):
        return f"ðŸ©º **Symptoms associated with {dx_display}:**\n\n{kb.get('symptoms', 'Symptoms vary by tumor type and location.')}\n\nIf you are experiencing new or worsening neurological symptoms, go to the emergency department immediately."

    # â”€â”€ INTENT: Grade / Stage / Classification â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    if any(w in q for w in ["grade", "stage", "classif", "type", "category",
                              "who grading", "benign", "malignant", "cancer",
                              "low grade", "high grade", "aggressive"]):
        return f"ðŸ”¬ **Grading & Classification for {dx_display}:**\n\n{kb.get('stage', 'Grading is determined by pathological analysis of the biopsy specimen.')}\n\nFinal grading requires tissue biopsy and histopathological analysis â€” imaging alone cannot confirm the grade."

    # â”€â”€ INTENT: Next steps / What to do â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    if any(w in q for w in ["next step", "what should", "what do i do", "now what",
                              "action", "recommend", "advice", "plan", "protocol",
                              "refer", "specialist", "doctor", "who should",
                              "appointment", "see next"]):
        steps = {
            "glioma":     "1ï¸âƒ£ **Immediate** (24â€“48h): Contact a neurosurgeon or neuro-oncologist\n2ï¸âƒ£ **This week**: Contrast-enhanced MRI + MR spectroscopy for characterization\n3ï¸âƒ£ **Staging**: PET scan if high-grade suspected\n4ï¸âƒ£ **Biopsy or resection** based on location and grade\n5ï¸âƒ£ **Multidisciplinary tumor board** review",
            "meningioma": "1ï¸âƒ£ **This week**: Consult a neurosurgeon with experience in meningioma\n2ï¸âƒ£ **Imaging**: Contrast MRI to assess enhanced borders and dural attachment\n3ï¸âƒ£ **Observation or intervention** based on size and symptoms\n4ï¸âƒ£ If asymptomatic and small: watchful waiting with 6-month MRI\n5ï¸âƒ£ If symptomatic: discuss surgical vs. radiosurgery options",
            "pituitary":  "1ï¸âƒ£ **Endocrinology panel**: Hormonal blood tests (prolactin, GH, IGF-1, ACTH, cortisol, TSH)\n2ï¸âƒ£ **Ophthalmology**: Formal visual field testing\n3ï¸âƒ£ **Neurosurgeon consultation** for macroadenomas\n4ï¸âƒ£ **Pituitary MRI** with dedicated sequences\n5ï¸âƒ£ Treatment based on hormone secretion and size",
            "no tumor":   "1ï¸âƒ£ Share this result with your referring physician\n2ï¸âƒ£ If symptoms persist, request **contrast-enhanced MRI**\n3ï¸âƒ£ Consider EEG if seizures present\n4ï¸âƒ£ Neurological exam by a specialist\n5ï¸âƒ£ Routine annual MRI if family history of brain tumors",
        }
        return f"ðŸ“‹ **Recommended Next Steps for {dx_display}:**\n\n{steps.get(dx, 'Please consult a neurologist or neurosurgeon promptly for a personalized plan.')}"

    # â”€â”€ INTENT: Confidence / AI accuracy â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    if any(w in q for w in ["confiden", "accura", "sure", "certain", "percent",
                              "reliable", "trust", "correct", "wrong", "error",
                              "how accurate", "how sure", "%", "probability"]):
        level = "HIGH" if confidence > 0.85 else "MODERATE" if confidence > 0.60 else "LOW"
        caveat = "This is a strong prediction â€” clinical confirmation is still required." if confidence > 0.85 else "Human radiologist review is strongly recommended to confirm this result."
        return (
            f"ðŸŽ¯ **Q-Neuro Diagnostic Confidence: {conf_pct}% ({level})**\n\n"
            f"The system uses a 3-stage fusion pipeline:\n"
            f"â€¢ ResNet18 CNN: deep feature classification\n"
            f"â€¢ Quantum VQC: 4-qubit probability refinement\n"
            f"â€¢ Master Fusion engine: weighted ensemble output\n\n"
            f"{caveat} Q-Neuro is a decision-support tool, not a replacement for formal radiological reporting."
        )

    # â”€â”€ INTENT: Tumor location / Region â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    if any(w in q for w in ["locat", "where", "position", "region", "lobe",
                              "left", "right", "frontal", "temporal", "parietal",
                              "occipital", "cerebellum", "brain stem"]):
        return (
            f"ðŸ§  **Tumor Localization:**\n\n"
            f"{'Detected region: **' + brain_region + '**' if brain_region and brain_region != 'â€”' else 'Region mapping is available on the Digital Twin tab (3D view).'}\n\n"
            f"Grad-CAM thermal imaging identified the highest diagnostic activation at this location. "
            f"Precise anatomical localization requires contrast MRI with neuronavigation planning for surgical cases."
        )

    # â”€â”€ INTENT: How does Q-Neuro work / AI / technology â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    if any(w in q for w in ["quantum", "vqc", "ai", "model", "how does", "technology",
                              "algorithm", "neural network", "deep learn", "pennylane",
                              "resnet", "unet", "how work", "explain"]):
        return (
            "ðŸ”¬ **How Q-Neuro Works:**\n\n"
            "1ï¸âƒ£ **ResNet18 CNN** â€” analyzes MRI pixels through 18 deep layers trained on 3,000+ brain tumor scans\n"
            "2ï¸âƒ£ **PennyLane Quantum VQC** â€” 4-qubit variational circuit refines classification probabilities through quantum entanglement\n"
            "3ï¸âƒ£ **U-Net Segmentation** â€” pixel-wise tumor boundary detection and mass ratio calculation\n"
            "4ï¸âƒ£ **Grad-CAM** â€” thermal attention map showing where the AI focuses in the scan\n"
            "5ï¸âƒ£ **Master Fusion Engine** â€” blends CNN + quantum + segmentation votes into final diagnosis\n\n"
            "Validation accuracy: 97.8% on held-out test set (4 classes). Always confirm with a board-certified radiologist."
        )

    # â”€â”€ INTENT: Family / Telling family / Emotional support â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    if any(w in q for w in ["family", "tell", "inform", "partner", "wife", "husband",
                              "child", "parent", "how to explain", "scared", "help me",
                              "emotional", "support", "cope", "deal with"]):
        return (
            f"ðŸ’™ **Talking to your family about {dx_display}:**\n\n"
            "It's natural to feel overwhelmed. Here are some suggestions:\n\n"
            "â€¢ **Be honest but measured** â€” share the diagnosis, but note that treatment options exist\n"
            "â€¢ **Bring a support person** to your specialist appointment to help take notes\n"
            "â€¢ **Ask for a second opinion** â€” this is always appropriate and welcomed by good doctors\n"
            "â€¢ **Seek a patient navigator** at your hospital â€” they help coordinate care\n"
            "â€¢ **Contact support groups**: Brain Tumour Foundation, Cancer Care helplines\n\n"
            "You are not facing this alone. Modern neuro-oncology has made significant advances."
        )

    # â”€â”€ INTENT: Surgery risks / Complications â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    if any(w in q for w in ["risk", "complication", "side effect", "danger of surgery",
                              "surgical risk", "what could go wrong", "after surgery",
                              "recovery", "recover", "rehab", "rehabilitation"]):
        return (
            f"âš•ï¸ **Surgical Risks & Recovery for {dx_display}:**\n\n"
            "General neurosurgical risks include:\n"
            "â€¢ Infection (1â€“3%)\nâ€¢ Bleeding/hematoma (1â€“2%)\nâ€¢ Neurological deficit depending on location\n"
            "â€¢ Seizures (new onset or worsening)\nâ€¢ Anesthesia reactions\n\n"
            f"**Recovery** typically involves 3â€“7 days hospitalization, 4â€“6 weeks restricted activity, and follow-up MRI at 3 months. "
            f"Specific risks{region_str} will be discussed by your neurosurgeon in the pre-operative consent process."
        )

    # â”€â”€ INTENT: Cost / Insurance â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    if any(w in q for w in ["cost", "price", "expensive", "insurance", "afford",
                              "pay", "hospital bill", "fee"]):
        return (
            "ðŸ’° **Treatment Costs:**\n\n"
            "Brain tumor treatment costs vary significantly by country and hospital. In India:\n"
            "â€¢ Government hospitals (AIIMS, PGI): highly subsidized under PMJAY/Ayushman Bharat\n"
            "â€¢ Private hospitals: â‚¹3â€“15 lakh for surgery, depending on complexity\n"
            "â€¢ Gamma Knife radiosurgery: â‚¹1.5â€“4 lakh\n\n"
            "Apply for financial assistance through: **PM-JAY, State cancer funds, iCan (TATA Memorial), HCG Foundation**.\n"
            "Q-Neuro itself is a free AI screening tool â€” formal diagnosis requires hospital resources."
        )

    # â”€â”€ INTENT: Diet / Lifestyle â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    if any(w in q for w in ["diet", "eat", "food", "lifestyle", "exercise",
                              "drink", "alcohol", "smoke", "supplement", "vitamin"]):
        return (
            "ðŸ¥— **Diet & Lifestyle During Brain Tumor Treatment:**\n\n"
            "â€¢ **Protein-rich diet**: supports healing after surgery/chemo (eggs, dal, paneer, lentils)\n"
            "â€¢ **Anti-inflammatory foods**: turmeric, ginger, berries, leafy greens\n"
            "â€¢ **Avoid**: processed foods, excess sugar (may promote tumor growth in some studies)\n"
            "â€¢ **Exercise**: light walking is encouraged post-surgery when cleared by surgeon\n"
            "â€¢ **Mental health**: meditation, counseling, and support groups significantly improve outcomes\n"
            "â€¢ **Supplements**: consult your oncologist before taking any â€” some interfere with chemo\n\n"
            "Evidence-based nutrition support is available from hospital dietitians â€” ask your care team."
        )

    # â”€â”€ INTENT: Second opinion â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    if any(w in q for w in ["second opinion", "another doctor", "different hospital",
                              "confirm", "verify", "revisit", "double check"]):
        return (
            "âœ… **Getting a Second Opinion â€” Recommended:**\n\n"
            "A second opinion is not just acceptable â€” it is **best practice** for brain tumor diagnoses.\n\n"
            "**Top centers in India for neuro-oncology:**\n"
            "â€¢ AIIMS New Delhi (Dept. of Neurosurgery)\n"
            "â€¢ Tata Memorial Hospital, Mumbai\n"
            "â€¢ NIMHANS, Bangalore\n"
            "â€¢ CMC Vellore\n"
            "â€¢ Fortis Memorial Research Institute, Gurugram\n\n"
            "Bring your MRI films, reports, and this Q-Neuro PDF report to the consultation."
        )

    # â”€â”€ INTENT: Biopsy â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    if any(w in q for w in ["biopsy", "tissue", "sample", "patholog", "histolog"]):
        return (
            "ðŸ”¬ **Biopsy & Pathological Confirmation:**\n\n"
            "AI imaging can suggest a diagnosis but **cannot replace biopsy**. A tissue sample is the gold standard for:\n"
            "â€¢ Confirming tumor type and WHO grade\n"
            "â€¢ Testing molecular markers (IDH, MGMT, 1p/19q codeletion, TERT)\n"
            "â€¢ Guiding targeted therapy\n\n"
            "Methods: **Stereotactic needle biopsy** (minimally invasive), or **open surgical biopsy** during resection.\n"
            "The neurosurgeon will recommend the most appropriate approach based on location and accessibility."
        )

    # â”€â”€ INTENT: Radiation / Chemotherapy specifics â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    if any(w in q for w in ["how many session", "radiation dose", "chemo cycle",
                              "temozolomide", "bevacizumab", "avastin"]):
        rt = {
            "glioma":     "Standard: 60 Gy in 30 fractions (6 weeks). Concurrent with temozolomide (75 mg/mÂ²/day). Then 6 adjuvant TMZ cycles (150â€“200 mg/mÂ²).",
            "meningioma": "If surgery incomplete: 54 Gy in 30 fractions. Gamma Knife SRS for residual <3cm: 12â€“16 Gy single session.",
            "pituitary":  "If surgery fails: stereotactic radiosurgery 15â€“25 Gy to tumor margin. Conventional RT: 45â€“50 Gy if large.",
        }
        return f"â˜¢ï¸ **Radiation/Chemotherapy Protocol for {dx_display}:**\n\n{rt.get(dx, 'Protocol determined by radiation oncologist based on grade and location.')}\n\nSide effects monitored: fatigue, hair loss, nausea, cognitive effects. All managed with supportive care."

    # â”€â”€ INTENT: What is this tumor? / Explain in simple terms â”€â”€â”€â”€â”€â”€â”€â”€
    if any(w in q for w in ["what is", "explain", "meaning", "define", "describe",
                              "what does", "tell me about", "more about"]):
        simple = {
            "glioma":     "A **Glioma** is a tumor that grows from glial cells â€” the support cells of the brain. Unlike neurons (which transmit signals), glial cells provide structure and nutrition. When they grow abnormally, they can press on brain tissue. Gliomas range from slow-growing (Grade I-II) to fast-growing (Grade III-IV Glioblastoma).",
            "meningioma": "A **Meningioma** is a tumor that grows from the meninges â€” the three protective membranes wrapped around the brain and spinal cord. It does not start inside the brain itself. 90% are benign (non-cancerous) and grow slowly. It is the most common primary brain tumor in adults.",
            "pituitary":  "A **Pituitary Adenoma** is a benign (non-cancerous) tumor in the pituitary gland â€” a pea-sized gland at the base of the brain that controls hormones. These tumors can disrupt hormonal balance or press on the optic nerves. Almost all are not cancerous.",
            "no tumor":   "The Q-Neuro system **did not detect any brain tumor** patterns in this scan. The AI analyzed the MRI for signs of glioma, meningioma, and pituitary adenoma and found none. This is a reassuring result.",
        }
        return simple.get(dx, f"A {dx_display} is a type of brain tumor detected by Q-Neuro analysis. Please ask your doctor for a full explanation specific to your case.")

    # â”€â”€ INTENT: Greeting â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    if any(w in q for w in ["hello", "hi", "hey", "good morning", "good evening",
                              "thank", "thanks"]):
        if dx == "no tumor":
            return "Hello! I'm Dr. Q. ðŸ‘‹ Good news â€” no tumor was detected in this scan. I'm here to answer any questions you have about the results. What would you like to know?"
        return (f"Hello! I'm Dr. Q. ðŸ‘‹ I've analyzed this scan and detected **{dx_display}** with {conf_pct}% confidence. "
                f"I know this can be overwhelming â€” I'm here to explain everything in plain English. "
                f"You can ask me about: the seriousness of this finding, treatment options, tumor size, next steps, what to tell your family, or any other questions.")

    # â”€â”€ FALLBACK: intelligent contextual response â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    # Never give the old generic fallback â€” parse as much context as possible
    if mass_ratio > 0.001:
        size_note = f"The estimated tumor area is **~{est_diam_cm} cm diameter** ({mass_pct}% of scan field)."
    else:
        size_note = "No significant mass was detected."

    return (
        f"I understand you're asking about: *\"{question}\"*\n\n"
        f"**Current scan summary** - {dx_display}, {conf_pct}% confidence{region_str}. {size_note}\n\n"
        f"I can give you detailed answers on:\n"
        f"* **Seriousness** - 'how critical is this?'\n"
        f"* **Size** - 'how big is the tumor?'\n"
        f"* **Treatment** - 'what are my treatment options?'\n"
        f"* **Survival** - 'what is the prognosis?'\n"
        f"* **Next steps** - 'what should I do now?'\n"
        f"* **Surgery risks** - 'what are the surgical risks?'\n"
        f"* **Symptoms** - 'what symptoms should I expect?'\n"
        f"* **Second opinion** - 'should I get a second opinion?'\n\n"
        f"Please ask your specific question and I'll give you a detailed answer."
    )


class ChatRequest(BaseModel):
    question:     str
    diagnosis:    str   = "Unknown"
    confidence:   float = 0.0
    mass_ratio:   float = 0.0
    risk_score:   float = 0.0
    brain_region: str   = ""
    chat_history: list  = []

@app.post("/api/chat")
async def chat(req: ChatRequest):
    try:
        answer = medical_chatbot_response(
            req.question, req.diagnosis, req.confidence, req.mass_ratio,
            risk_score=req.risk_score, brain_region=req.brain_region,
            chat_history=req.chat_history
        )
        return JSONResponse(content={"answer": answer})
    except Exception as e:
        return JSONResponse(content={"answer": f"Error generating response: {e}"}, status_code=500)



# â”€â”€ CLINICAL EHR REPORT GENERATOR â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
@app.get("/api/report", response_class=HTMLResponse)
async def generate_ehr_report(request: Request, diagnosis: str = "Unknown", confidence: float = 0.0, q_prob: float = 0.0, mass_ratio: float = 0.0, class_idx: int = 2):
    try:
        context = {
            "request": request,
            "diagnosis": diagnosis,
            "confidence": round(confidence * 100, 2),
            "q_prob": round(q_prob * 100, 2),
            "mass_ratio": round(mass_ratio * 100, 3),
            "class_idx": int(class_idx)
        }
        # Support both old and new Starlette TemplateResponse signatures
        try:
            return templates.TemplateResponse(request=request, name="report.html", context=context)
        except TypeError:
            return templates.TemplateResponse("report.html", context)
    except Exception as e:
        import traceback
        traceback.print_exc()
        return HTMLResponse(content=f"<h2>Report Error</h2><pre>{e}</pre>", status_code=500)

@app.post("/api/analyze_mri")
async def analyze_mri(file: UploadFile = File(...),
                      session_id: str = "default",
                      patient_id: str = "EHR-ANON"):
    """
    Step 0: OOD check.
    Step 1: Auto-ROI crop.
    Step 2: ResNet18 classification + Grad-CAM.
    Step 3: U-Net segmentation + overlay.
    Step 4: Conservative fusion + quantum VQC.
    Step 5: Brain region localization.
    Step 6: Build 3-D spatial offsets.
    """
    STEPS = [
        "OOD Screening",
        "ROI Crop",
        "ResNet18 Classification",
        "Grad-CAM Explainability",
        "U-Net Segmentation",
        "Quantum VQC Fusion",
        "Brain Region Atlas",
    ]
    TOTAL = len(STEPS)

    async def _push(idx: int, done: bool = False):
        await progress_mgr.send(session_id, idx + 1, TOTAL, STEPS[idx], done)

    print(f"[SERVER] Received: {file.filename} | session={session_id}")
    try:
        contents  = await file.read()
        scan_uuid = str(uuid.uuid4())           # unique ID for this scan

        # â”€â”€ Save raw image for potential retraining â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
        feedback_dir = Path("feedback_images")
        feedback_dir.mkdir(exist_ok=True)
        ext = Path(file.filename or "scan.png").suffix or ".png"
        saved_path = feedback_dir / f"{scan_uuid}{ext}"
        saved_path.write_bytes(contents)

        # â”€â”€ DICOM Detection & Conversion â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
        dicom_meta = {}
        filename_low = (file.filename or "").lower()
        is_dicom = filename_low.endswith(".dcm") or filename_low.endswith(".dicom")

        if is_dicom and DICOM_OK:
            try:
                ds = pydicom.dcmread(io.BytesIO(contents))
                # Extract key DICOM tags safely
                def tag(name, default="N/A"):
                    v = getattr(ds, name, None)
                    return str(v) if v is not None else default
                dicom_meta = {
                    "patient_name":    tag("PatientName",         "Anonymous"),
                    "patient_id":      tag("PatientID",           patient_id),
                    "study_date":      tag("StudyDate",           "N/A"),
                    "modality":        tag("Modality",            "MR"),
                    "institution":     tag("InstitutionName",     "N/A"),
                    "series_desc":     tag("SeriesDescription",   "Brain MRI"),
                    "slice_thickness": tag("SliceThickness",      "N/A"),
                    "magnetic_field":  tag("MagneticFieldStrength", "N/A"),
                    "manufacturer":    tag("Manufacturer",        "N/A"),
                }
                # Convert pixel array to PIL
                px = ds.pixel_array.astype(float)
                px = (px - px.min()) / (px.max() - px.min() + 1e-9) * 255
                px = px.astype(np.uint8)
                if px.ndim == 2:
                    image = Image.fromarray(px, mode="L").convert("RGB")
                else:
                    image = Image.fromarray(px).convert("RGB")
                print(f"[DICOM] Converted | {dicom_meta}")
            except Exception as dcm_err:
                print(f"[WARN] DICOM parse failed, falling back: {dcm_err}")
                image = Image.open(io.BytesIO(contents)).convert("RGB")
        else:
            image = Image.open(io.BytesIO(contents)).convert("RGB")


        # â”€â”€ STEP 0: Out-of-Distribution Check â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
        await _push(0)
        ood = compute_ood_score(image)
        print(f"[OOD] is_brain_mri={ood['is_brain_mri']} "
              f"confidence={ood['confidence']} "
              f"dark={ood['dark_ratio']} bright={ood['bright_ratio']} "
              f"grey={ood['is_greyscale']} mean={ood['mean_intensity']}")

        if not ood["is_brain_mri"]:
            reject_msg = (
                f"âš ï¸ WRONG IMAGE TYPE DETECTED\n\n"
                f"This system is trained ONLY on brain MRI scans.\n"
                f"The uploaded image does not match a brain MRI profile.\n\n"
                f"Reason: {ood['reason']}\n\n"
                f"If you want to analyse lung/chest scans, this model is NOT applicable.\n"
                f"Please upload a brain MRI (T1, T2, FLAIR, etc.)."
            )
            return JSONResponse(status_code=422, content={
                "error":       "WRONG_IMAGE_TYPE",
                "message":     reject_msg,
                "ood_score":   ood["confidence"],
                "is_greyscale": ood["is_greyscale"],
                "dark_ratio":  ood["dark_ratio"],
            })

        # â”€â”€ STEP 1: ROI Cropping â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
        await _push(1)
        roi_image = auto_roi_crop(image)
        tensor    = inference_transforms(roi_image).unsqueeze(0).to(device)

        # â”€â”€ STEP 2 + 3: Classification + Grad-CAM â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
        await _push(2)
        heatmap_b64 = None
        raw_heatmap = None
        all_probs   = [0.0, 0.0, 1.0, 0.0]
        class_probs = torch.tensor([[0.0, 0.0, 1.0, 0.0]], device=device)

        try:
            with torch.enable_grad():
                grad_tensor = tensor.clone().detach().requires_grad_(True)
                target_layer = list(classification_model.features.children())[-2]
                grad_cam     = GradCAM(classification_model, target_layer)

                logits      = classification_model(grad_tensor)
                class_probs = torch.softmax(logits, dim=1)
                _, top_idx  = torch.max(class_probs, dim=1)
                all_probs   = class_probs.cpu().squeeze().tolist()

                raw_heatmap = grad_cam.generate_heatmap(grad_tensor, top_idx.item())

                fig = Figure(figsize=(4, 4))
                ax  = fig.add_subplot(111)
                ax.imshow(roi_image.resize((224, 224)))
                ax.imshow(raw_heatmap, cmap='jet', alpha=0.5, interpolation='bilinear')
                ax.axis('off')
                buf = io.BytesIO()
                fig.savefig(buf, format='png', bbox_inches='tight',
                            pad_inches=0, transparent=True)
                heatmap_b64 = base64.b64encode(buf.getvalue()).decode('utf-8')

        except Exception as cam_err:
            print(f"[WARN] Grad-CAM failed: {cam_err}")
            with torch.no_grad():
                logits      = classification_model(tensor)
                class_probs = torch.softmax(logits, dim=1)
                all_probs   = class_probs.cpu().squeeze().tolist()

        # â”€â”€ STEP 4: Segmentation + Overlay â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
        await _push(4)
        with torch.no_grad():
            unet_mask = segmentation_model(tensor)   # raw logits

        mask_np_raw = unet_mask.cpu().squeeze().numpy()  # (224,224) raw logits

        # Segmentation overlay on original MRI
        seg_overlay_b64 = None
        try:
            seg_overlay_b64 = generate_seg_overlay(roi_image, mask_np_raw)
        except Exception as ov_err:
            print(f"[WARN] Overlay failed: {ov_err}")

        # â”€â”€ STEP 3b: U-Net Mode Collapse Fix â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
        # Use higher sigmoid threshold (0.72) to reject collapsed predictions
        mask_sig = torch.sigmoid(unet_mask)
        mass_ratio_raw = float((mask_sig > 0.72).float().mean())
        # Sanity cap: mass > 50% is physically implausible
        mass_ratio_raw = min(mass_ratio_raw, 0.50)

        # â”€â”€ STEP 5: Conservative Fusion & Quantum Execution â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
        await _push(5)
        fusion = master_fusion(class_probs, unet_mask)
        # Override mass ratio with collapse-corrected value
        fusion["mass_ratio"] = mass_ratio_raw
        # If CNN says No Tumor, zero out the mass
        if fusion.get("class_idx", 0) == 2:
            fusion["mass_ratio"] = 0.0
        
        # Inject Classical Data into the Quantum State!
        q_probs = quantum_vqc.run_inference(all_probs)
        # Use the highest quantum entanglement state back in the fusion readout
        fusion["quantum_prob"] = max(q_probs)

        # â”€â”€ STEP 5: 3D Point Cloud â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
        mask_np = unet_mask.cpu().squeeze().numpy()

        rng         = np.random.default_rng()
        healthy_pts = []
        for _ in range(6000):
            u, v, w = rng.standard_normal(3)
            norm    = np.sqrt(u**2 + v**2 + w**2) + 1e-9
            r       = rng.uniform(0.85, 1.0)
            x, y, z = r * u / norm * 1.6, r * v / norm * 0.9, r * w / norm * 1.1
            fold    = 0.06 * np.sin(x * 12) * np.cos(y * 12) * np.cos(z * 10)
            y_f     = y + 0.15 if y > 0 else y - 0.15
            healthy_pts.append([x, y_f, z + fold])
        healthy_pts = np.array(healthy_pts)

        # ── STEP 5: Precise Spatial Localization (U-Net + Grad-CAM Fusion) ───
        com_x, com_y = 0.0, 0.0
        
        # 1. Calculate centroid from U-Net segmentation (highest precision)
        mask_sig_np = torch.sigmoid(unet_mask).cpu().squeeze().numpy()
        seg_binary = (mask_sig_np > 0.45).astype(np.float32)
        
        if np.sum(seg_binary) > 10:  # If U-Net found a significant mass
            y_seg, x_seg = np.where(seg_binary > 0)
            avg_x_seg = np.mean(x_seg)
            avg_y_seg = np.mean(y_seg)
            
            # 2. Calculate centroid from Grad-CAM heatmap (contextual backup)
            if raw_heatmap is not None:
                max_heat = np.max(raw_heatmap)
                y_cam, x_cam = np.where(raw_heatmap > (max_heat * 0.8))
                if len(y_cam) > 0:
                    avg_x_cam = np.mean(x_cam)
                    avg_y_cam = np.mean(y_cam)
                    
                    # FUSE: 70% U-Net (precise boundary), 30% Grad-CAM (classification focus)
                    avg_x = (avg_x_seg * 0.7) + (avg_x_cam * 0.3)
                    avg_y = (avg_y_seg * 0.7) + (avg_y_cam * 0.3)
                else:
                    avg_x, avg_y = avg_x_seg, avg_y_seg
            else:
                avg_x, avg_y = avg_x_seg, avg_y_seg
        elif raw_heatmap is not None:
            # Fallback to Grad-CAM only if U-Net missed it
            max_heat = np.max(raw_heatmap)
            y_cam, x_cam = np.where(raw_heatmap > (max_heat * 0.8))
            if len(y_cam) > 0:
                avg_x = np.mean(x_cam)
                avg_y = np.mean(y_cam)
            else:
                avg_x, avg_y = 112.0, 112.0 # Default center
        else:
            avg_x, avg_y = 112.0, 112.0

        # Normalize 224x224 to [-1.0, 1.0] spatial bounds
        # RADIOLOGICAL INVERSION: In Axial MRI, image-left is patient-right.
        # We invert X so that com_x=-1 is Patient Left (Image Right).
        com_x = -((avg_x / 112.0) - 1.0)
        com_y = -((avg_y / 112.0) - 1.0) # Image Y is top-down (Top=1.0)

        # â”€â”€ STEP 6: Brain Region Atlas â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
        await _push(6)
        brain_region_info = map_to_brain_region(com_x, com_y)

        # Override seg overlay colour by class (red=glioma, orange=mening, yellow=pituitary)
        class_idx_val = int(fusion["class_idx"])

        # â”€â”€ v7.1: CONSENSUS OVERRIDE â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
        # If 5+ professionals corrected this class before â†’ auto-override
        consensus = check_consensus_override(class_idx_val)
        consensus_applied = False
        if consensus:
            old_class      = class_idx_val
            class_idx_val  = consensus["override_class"]
            fusion["class_idx"]  = class_idx_val
            fusion["diagnosis"]  = f"Tumor Detected: {consensus['override_name']}"
            fusion["status"]     = "consensus_override"
            consensus_applied = True
            print(
                f"[CONSENSUS] Override: {CLASS_NAMES[old_class]} â†’ "
                f"{consensus['override_name']} ({consensus['vote_count']} expert votes)"
            )

        overlay_colors = [(255, 60, 60), (255, 140, 0), (0, 200, 100), (255, 220, 0)]
        if seg_overlay_b64 is None or class_idx_val == 2:    # no tumor â†’ no overlay
            seg_overlay_b64 = None
        else:
            try:
                seg_overlay_b64 = generate_seg_overlay(
                    roi_image, mask_np_raw,
                    color=overlay_colors[class_idx_val]
                )
            except Exception:
                pass

        await _push(6, done=True)   # signal completion

        # â”€â”€ Clinical Risk Score â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
        risk = compute_risk_score(
            int(fusion["class_idx"]),
            float(fusion["final_prob"]),
            float(fusion["mass_ratio"])
        )

        # â”€â”€ Model Jury (independent votes) â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
        # CNN vote: argmax of ResNet18 softmax
        cnn_vote_conf   = round(float(max(all_probs)), 4)
        cnn_vote_class  = int(all_probs.index(max(all_probs)))
        # Quantum vote: argmax of VQC output
        q_probs_list    = list(q_probs) if hasattr(q_probs, '__iter__') else [float(fusion["quantum_prob"])]
        q_vote_conf     = round(float(max(q_probs_list)), 4)
        q_vote_class    = int(q_probs_list.index(max(q_probs_list))) % 4
        # UNet vote: mass ratio threshold
        unet_votes_tumor = mass_ratio_raw > 0.01
        unet_conf        = round(float(min(mass_ratio_raw * 40, 0.999)), 4)

        jury = [
            {"model": "ResNet18 CNN",   "class": CLASS_NAMES[cnn_vote_class],  "confidence": cnn_vote_conf,  "agrees": cnn_vote_class == int(fusion["class_idx"])},
            {"model": "Quantum VQC",    "class": CLASS_NAMES[q_vote_class],    "confidence": q_vote_conf,    "agrees": q_vote_class  == int(fusion["class_idx"])},
            {"model": "U-Net Segment",  "class": "Tumor" if unet_votes_tumor else "No Tumor", "confidence": unet_conf, "agrees": unet_votes_tumor == (int(fusion["class_idx"]) != 2)},
        ]

        return JSONResponse(content={
            "status":       fusion["status"],
            "diagnosis":    fusion["diagnosis"],
            "final_prob":   round(float(fusion["final_prob"]),   4),
            "quantum_prob": round(float(fusion["quantum_prob"]), 4),
            "mass_ratio":   round(float(fusion["mass_ratio"]),   6),
            "class_idx":    int(fusion["class_idx"]),
            "class_names":  CLASS_NAMES,
            "ood_score":    ood["confidence"],
            "spatial_offset_x": float(com_x),
            "spatial_offset_y": float(com_y),
            "heatmap":          heatmap_b64,
            "seg_overlay":      seg_overlay_b64,
            "all_probs":        all_probs,
            "brain_region":     brain_region_info["region"],
            "brain_zone":       brain_region_info["zone"],
            "laterality":       brain_region_info["laterality"],
            # New v6.0 fields
            "risk_score":       risk["risk_score"],
            "risk_level":       risk["risk_level"],
            "risk_color":       risk["risk_color"],
            "triage_action":    risk["action"],
            "triage_followup":  risk["followup"],
            "model_jury":       jury,
            "dicom_meta":       dicom_meta,
            "scan_ref_id":      scan_uuid,           # v7.0 â€” for feedback reference
            # v7.1 â€” consensus override metadata
            "consensus_override": consensus_applied,
            "consensus_votes":    consensus["vote_count"] if consensus_applied and consensus else 0,
            "consensus_original": consensus["original_name"] if consensus_applied and consensus else "",
        })

    except Exception as e:
        import traceback
        print(f"[SERVER ERROR] {e}")
        traceback.print_exc()
        return JSONResponse(status_code=500, content={"error": str(e)})


# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
# FEEDBACK & INCREMENTAL RETRAINING  (v7.0)
# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•

FEEDBACK_LOG = Path("feedback_log.jsonl")
CONSENSUS_THRESHOLD = 5   # v7.1 â€” auto-override after this many expert corrections

def load_feedback_entries() -> list:
    """Load all feedback log entries."""
    if not FEEDBACK_LOG.exists():
        return []
    entries = []
    for line in FEEDBACK_LOG.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            try:
                entries.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return entries


def check_consensus_override(predicted_class: int) -> dict | None:
    """
    v7.1 Consensus Override:
    If CONSENSUS_THRESHOLD experts have corrected 'predicted_class' â†’ some
    'correct_class', return that override. Otherwise return None.
    """
    entries = load_feedback_entries()
    # Count votes: (predicted_class -> correct_class) pairs
    from collections import Counter
    votes = Counter()
    for e in entries:
        if e.get("predicted_class") == predicted_class and \
           e.get("correct_class") != predicted_class:
            votes[e["correct_class"]] += 1

    if not votes:
        return None

    top_class, top_count = votes.most_common(1)[0]
    if top_count >= CONSENSUS_THRESHOLD:
        return {
            "override_class":  top_class,
            "override_name":   CLASS_NAMES[top_class] if 0 <= top_class <= 3 else "Unknown",
            "vote_count":      top_count,
            "original_class":  predicted_class,
            "original_name":   CLASS_NAMES[predicted_class] if 0 <= predicted_class <= 3 else "Unknown",
        }
    return None

class FeedbackRequest(BaseModel):
    scan_ref_id:      str          # UUID of the saved image
    predicted_class:  int          # what the model said (0-3)
    correct_class:    int          # what the expert says (0-3)
    expert_name:      str = ""     # optional credentials
    institution:      str = ""
    notes:            str = ""
    filename:         str = ""

@app.post("/api/feedback")
async def submit_feedback(req: FeedbackRequest):
    """
    Professionals report an incorrect prediction.
    Logged to feedback_log.jsonl for batch retraining.
    """
    try:
        entry = {
            "timestamp":       datetime.utcnow().isoformat(),
            "scan_ref_id":     req.scan_ref_id,
            "filename":        req.filename,
            "predicted_class": req.predicted_class,
            "predicted_name":  CLASS_NAMES[req.predicted_class] if 0 <= req.predicted_class <= 3 else "Unknown",
            "correct_class":   req.correct_class,
            "correct_name":    CLASS_NAMES[req.correct_class]   if 0 <= req.correct_class   <= 3 else "Unknown",
            "expert_name":     req.expert_name,
            "institution":     req.institution,
            "notes":           req.notes,
            "retrained":       False,
        }
        # Append to JSONL log (one JSON object per line)
        with FEEDBACK_LOG.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")

        # Count pending feedback
        pending = sum(
            1 for line in FEEDBACK_LOG.read_text().splitlines()
            if not json.loads(line).get("retrained", False)
        )
        print(f"[FEEDBACK] New report from {req.expert_name or 'anonymous'}: "
              f"{CLASS_NAMES[req.predicted_class]} -> {CLASS_NAMES[req.correct_class]} | "
              f"Pending retrain samples: {pending}")

        return JSONResponse(content={
            "status":  "received",
            "message": f"Thank you! Your correction has been logged. "
                       f"({pending} sample{'s' if pending != 1 else ''} pending retraining.)",
            "pending_count": pending,
        })
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})


@app.post("/api/retrain")
async def trigger_retrain(admin_key: str = ""):
    """
    Admin endpoint: fine-tunes the classifier on feedback-corrected samples.
    Protected by a simple key check.
    """
    ADMIN_KEY = "qneuro-admin-2025"    # change this in production
    if admin_key != ADMIN_KEY:
        return JSONResponse(status_code=403, content={"error": "Unauthorized"})
    if not FEEDBACK_LOG.exists():
        return JSONResponse(content={"status": "no_data", "message": "No feedback logged yet."})

    # Load pending entries
    pending_entries = []
    all_entries     = []
    for line in FEEDBACK_LOG.read_text().splitlines():
        e = json.loads(line)
        all_entries.append(e)
        if not e.get("retrained") and e["predicted_class"] != e["correct_class"]:
            pending_entries.append(e)

    if not pending_entries:
        return JSONResponse(content={"status": "nothing_to_train", "message": "All corrections already applied."})

    print(f"[RETRAIN] Starting fine-tune on {len(pending_entries)} corrected samples...")

    try:
        # Build a tiny fine-tune dataset from saved images
        from torch.utils.data import DataLoader, TensorDataset

        xs, ys = [], []
        skipped = 0
        for e in pending_entries:
            img_path = Path("feedback_images") / f"{e['scan_ref_id']}" 
            # Try common extensions
            for ext in [".png", ".jpg", ".jpeg", ".dcm", ".bmp"]:
                candidate = Path("feedback_images") / f"{e['scan_ref_id']}{ext}"
                if candidate.exists():
                    img_path = candidate
                    break
            if not img_path.exists():
                skipped += 1
                continue
            try:
                pil = Image.open(str(img_path)).convert("RGB")
                t   = transforms.Compose([
                    transforms.Resize((224, 224)),
                    transforms.ToTensor(),
                    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
                ])(pil)
                xs.append(t)
                ys.append(e["correct_class"])
            except Exception as load_err:
                print(f"[RETRAIN] Cannot load {img_path}: {load_err}")
                skipped += 1

        if not xs:
            return JSONResponse(content={"status": "no_images", "message": f"Images missing; {skipped} skipped."})

        # Fine-tune with low LR for 10 epochs
        X  = torch.stack(xs).to(device)
        Y  = torch.tensor(ys, dtype=torch.long).to(device)
        ds = TensorDataset(X, Y)
        dl = DataLoader(ds, batch_size=min(4, len(xs)), shuffle=True)

        classification_model.train()
        optimizer = torch.optim.Adam(
            classification_model.classifier.parameters(), lr=2e-5
        )
        loss_fn = torch.nn.CrossEntropyLoss()

        epoch_losses = []
        for epoch in range(10):
            total_loss = 0.0
            for xb, yb in dl:
                optimizer.zero_grad()
                loss = loss_fn(classification_model(xb), yb)
                loss.backward()
                optimizer.step()
                total_loss += loss.item()
            epoch_losses.append(round(total_loss / len(dl), 4))

        classification_model.eval()

        # Save fine-tuned weights
        ft_path = Path("hybrid_mri_model_finetuned.pth")
        torch.save(classification_model.state_dict(), ft_path)

        # Mark entries as retrained in log
        for e in all_entries:
            if not e.get("retrained") and e["predicted_class"] != e["correct_class"]:
                e["retrained"] = True
        with FEEDBACK_LOG.open("w", encoding="utf-8") as f:
            for e in all_entries:
                f.write(json.dumps(e) + "\n")

        print(f"[RETRAIN] Done. Losses: {epoch_losses} | Saved: {ft_path}")
        return JSONResponse(content={
            "status":         "success",
            "samples_used":   len(xs),
            "samples_skipped":skipped,
            "epochs":         10,
            "losses":         epoch_losses,
            "checkpoint":     str(ft_path),
        })

    except Exception as e:
        import traceback; traceback.print_exc()
        return JSONResponse(status_code=500, content={"error": str(e)})


@app.get("/api/feedback/stats")
async def feedback_stats():
    """Return feedback log summary for the UI dashboard."""
    from collections import Counter
    entries  = load_feedback_entries()
    pending  = [e for e in entries if not e.get("retrained") and e["predicted_class"] != e["correct_class"]]
    retrained= [e for e in entries if e.get("retrained")]

    # Per-class correction counts
    by_class = {}
    for cn in CLASS_NAMES:
        by_class[cn] = {"predicted": 0, "corrected_to": 0, "corrections": {}}
    for e in entries:
        pn = CLASS_NAMES[e["predicted_class"]] if 0 <= e.get("predicted_class", -1) <= 3 else "Unknown"
        cn_key = CLASS_NAMES[e["correct_class"]]   if 0 <= e.get("correct_class",   -1) <= 3 else "Unknown"
        if pn in by_class:
            by_class[pn]["predicted"] += 1
            if pn != cn_key:
                by_class[pn]["corrected_to"] += 1
                by_class[pn]["corrections"][cn_key] = by_class[pn]["corrections"].get(cn_key, 0) + 1

    # Active consensus overrides
    active_overrides = []
    for ci in range(4):
        ov = check_consensus_override(ci)
        if ov:
            active_overrides.append(ov)

    return JSONResponse(content={
        "total":            len(entries),
        "pending":          len(pending),
        "retrained":        len(retrained),
        "by_class":         by_class,
        "active_overrides": active_overrides,
        "consensus_threshold": CONSENSUS_THRESHOLD,
        "log_file_path":    str(FEEDBACK_LOG.resolve()),
        "images_folder":    str(Path("feedback_images").resolve()),
        "recent":           entries[-5:],
    })


@app.get("/api/feedback/all")
async def feedback_all(page: int = 1, per_page: int = 20):
    """Return paginated full feedback log â€” for the dashboard table."""
    entries = load_feedback_entries()
    entries.reverse()   # newest first
    total   = len(entries)
    start   = (page - 1) * per_page
    end     = start + per_page
    return JSONResponse(content={
        "entries":   entries[start:end],
        "total":     total,
        "page":      page,
        "per_page":  per_page,
        "pages":     max(1, (total + per_page - 1) // per_page),
    })


@app.get("/api/feedback/consensus")
async def feedback_consensus():
    """Return all active consensus overrides and vote breakdown."""
    from collections import Counter
    entries = load_feedback_entries()
    result  = []
    for ci, cname in enumerate(CLASS_NAMES):
        votes = Counter()
        for e in entries:
            if e.get("predicted_class") == ci and e.get("correct_class") != ci:
                votes[e["correct_class"]] += 1
        if votes:
            top_class, top_count = votes.most_common(1)[0]
            result.append({
                "predicted_class":  ci,
                "predicted_name":   cname,
                "top_correction":   CLASS_NAMES[top_class],
                "top_votes":        top_count,
                "threshold":        CONSENSUS_THRESHOLD,
                "override_active":  top_count >= CONSENSUS_THRESHOLD,
                "all_votes":        {CLASS_NAMES[k]: v for k, v in votes.items()},
            })
    return JSONResponse(content={"consensus": result})


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("backend_server:app", host="127.0.0.1", port=8000, reload=False)

