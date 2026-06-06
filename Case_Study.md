### Case Study: Step-by-Step Pipeline Execution
To illustrate the complete inference lifecycle, we trace a single reference MRI (annotated with a visible parietal mass) through the Q-Neuro inference pipeline:

1.  **Input & Heuristic OOD Gating**: The user uploads image `scan_042.png`. The OOD engine calculates a dark-pixel ratio of 61.2% and an intensity mean of $31.0$, clearing the neuro-imaging thresholds. The backend proceeds.
2.  **Auto-ROI Cropping**: The bounding box matrix drops unnecessary padding, localizing the literal cranium and converting the image to a standardized $224 \times 224$ PyTorch tensor.
3.  **Classical Convolution (ResNet18)**: The tensor flows through 4 deep Convolutional layers. The linear head projects the probabilities: `[Glioma: 92.4%, Meningioma: 5.1%, No Tumor: 1.2%, Pituitary: 1.3%]`.
4.  **Quantum State Entanglement (VQC)**: The classical probability array `[0.924, 0.051, 0.012, 0.013]` is converted into phase rotation angles ($R_x, R_y$). The 4-qubit Quantum simulator executes operations, projecting the state through CNOT entanglement logic. The Pauli-Z expectation measures a refined Quantum certainty of **94.8%**.
5.  **Topological Segmentation (U-Net)**: Simultaneously, the mask generation yields a solid cluster of positive pixels, identifying a structural anomaly encompassing $12.1\%$ of the ROI space.
6.  **Master Fusion Engine**: The fusion criteria confirms that the CNN strongly suspects Glioma *and* the U-unet validates a physical $12\%$ morphological footprint. The logic binds the result, extracting the final Quantum confidence (94.8%) as the primary output telemetry.
7.  **Grad-CAM & 3D Visualization**: Gradients from Layer-4 of the ResNet are pooled. The center of mass of the resulting heat signature is mapped over the WebGL coordinate grid. The JS engine overlays a pulsing target-lock Reticle structurally over the 3D glitch-aesthetic Digital Twin, instantly localizing the tumor for the physician.
