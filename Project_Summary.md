# Q-Neuro: Simple Project Summary

## What Is This Project?

Q-Neuro is an AI-powered brain tumor detection system. A doctor or patient uploads a brain MRI scan, and the system automatically analyzes it, identifies whether a tumor is present, what type it is, and exactly where it is located — all within seconds.

---

## What Problem Does It Solve?

Diagnosing brain tumors from MRI scans is extremely difficult and time-consuming. It requires a highly trained specialist, and even then, human errors can happen. Misdiagnosing a tumor as healthy tissue (false negative) or flagging healthy tissue as a tumor (false positive) can have life-or-death consequences. Q-Neuro was built to act as a powerful second opinion tool that supports radiologists and doctors with fast, explainable, and highly accurate AI analysis.

---

## How Does It Work? (Step by Step)

### Step 1 — Safety Check
Before anything else, the system checks whether the uploaded image is actually a brain MRI. If someone accidentally uploads a chest X-ray, a photograph, or a random image, the system immediately rejects it and warns the user. This prevents the AI from making nonsense predictions on images it was never trained on.

### Step 2 — Smart Cropping
The system automatically cuts out the irrelevant black borders around the brain scan, focusing only on the actual brain tissue. This gives the AI a cleaner, more focused view to work with.

### Step 3 — Deep Learning Classification (ResNet18)
The cropped image is passed through a deep learning model called ResNet18. Think of this as a very experienced AI radiologist that has studied over 38,000 brain MRI scans. It analyzes patterns in the image and outputs a probability for each of four possible diagnoses: Glioma, Meningioma, Pituitary tumor, or No Tumor.

### Step 4 — Quantum Neural Network (QNN) Refinement
This is the most unique part of Q-Neuro. The probabilities from the ResNet model are then fed into a Quantum Neural Network — a cutting-edge AI component that runs on a simulated quantum computer. The quantum system processes the data through quantum gates and entanglement operations, which can capture complex patterns that traditional AI cannot. It produces a refined confidence score that goes beyond what classical computing alone can achieve.

### Step 5 — Tumor Location Mapping (Grad-CAM)
The system uses a technique called Grad-CAM to figure out exactly which region of the MRI image triggered the AI's decision. It generates a heat map showing where in the brain the suspicious area is located. These coordinates are then used to place a glowing target lock on the 3D Digital Twin visualization.

### Step 6 — Physical Mass Verification (U-Net)
A second AI model called U-Net independently scans the image to physically detect whether there is an actual mass present in the tissue. This acts as a cross-check. If the ResNet says there is no tumor but the U-Net finds a real mass, the system automatically overrides to flag a potential false negative. If ResNet says tumor but U-Net finds nothing, it suppresses the false alarm.

### Step 7 — Final Decision (Master Fusion)
The system combines the ResNet confidence score and the Quantum Network output using a weighted formula to produce a single final diagnosis probability. This blended approach is more reliable than either model alone.

### Step 8 — 3D Digital Twin Visualization
The final results are displayed on a stunning holographic 3D visualization of the brain built in WebGL. The brain is rendered as a glowing point cloud of thousands of dots connected by neural wiring. If a tumor is detected, a pulsating target lock reticle appears exactly at the location identified by the Grad-CAM heat map. The color of the reticle changes depending on the diagnosis — red for Glioma, amber for Meningioma, purple for Pituitary, and green for healthy.

### Step 9 — Clinical Report Export
Once the analysis is complete, the doctor can click a button to generate a formal clinical report that summarizes the diagnosis, confidence levels, tumor location, and system warnings. This report can be saved as a PDF for patient records.

### Step 10 — AI Medical Chatbot
After the scan is analyzed, the user can type questions directly into a chat window. The built-in AI agent can answer clinical questions like "What are the treatment options?", "What is the survival rate?", "How serious is this?", or "Where is the tumor located?" — all based on the actual diagnosis just made.

---

## What Are the Results?

The system was tested on 1,600 real brain MRI scans across all four categories. The results were:

- Overall Accuracy: 94.56%
- No Tumor detection: 99.3% recall (almost never misses a healthy brain)
- Pituitary tumor: 97.5% recall
- Meningioma: 98.3% recall
- Glioma: 83.3% recall (the hardest class due to visual similarity with other tumors)
- AUC scores ranged from 0.943 to 0.999 across all classes

---

## What Technologies Were Used?

- PyTorch and ResNet18 for deep learning classification
- PennyLane for the Quantum Neural Network simulation
- U-Net for tumor segmentation
- Grad-CAM for spatial explainability
- Three.js and WebGL for the 3D holographic brain visualization
- FastAPI for the web server backend
- Jinja2 for the clinical report template
- Plotly for the timeline gauge visualization

---

## Why Is This Research Important?

Q-Neuro demonstrates that quantum computing can be practically integrated into real clinical AI pipelines today — not in the future, but right now using quantum simulation. The combination of a classical deep learning backbone with a quantum refinement layer is a new and promising direction in medical AI. The system also addresses a major real-world deployment problem: what happens when users upload the wrong type of image? By solving this with the OOD detector, Q-Neuro is far more robust than standard research models that only work in controlled laboratory conditions.

---

## Who Is This For?

- Radiologists and neurosurgeons who need a fast second opinion
- Hospitals looking to automate initial MRI screening
- Researchers studying Quantum Machine Learning in medicine
- Students and academics exploring hybrid AI architectures
