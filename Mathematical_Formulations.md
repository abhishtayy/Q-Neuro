# Mathematical Formulation of the Hybrid Architecture

To rigorously define the integration between classical Deep Learning and non-linear Quantum probability mechanics, the pipeline's primary operational mathematics are formulated as follows:

## 1. Saliency Extraction (Grad-CAM)
The spatial localization of the tumor utilizes the final convolutional layer feature maps $A^k$. The gradient of the score for the predicted class $Y^c$ with respect to feature map activations is globally average-pooled to obtain the neuron importance weights $\alpha^c_k$:

$$ \alpha^c_k = \frac{1}{Z} \sum_i \sum_j \frac{\partial Y^c}{\partial A^k_{i,j}} $$

The localized heatmap is fundamentally the ReLU-activated linear combination of the forward-propagation feature maps:

$$ L^c_{Grad-CAM} = ReLU \left( \sum_k \alpha^c_k A^k \right) $$

## 2. Variational Quantum Circuit / Quantum Neural Network (VQC-QNN) Processing
To shift diagnostic interpolation into a non-linear Hilbert space, the Q-Neuro system uses a **Quantum Neural Network (QNN)** — specifically implemented as a Parameterized Variational Quantum Circuit (VQC) using PennyLane. Classical probabilities $P(x)$ are embedded into $n$ quantum wires via rotational amplitude scaling where $\theta_i = \pi \cdot P(x)_i$.

The quantum state $|\psi_{out}\rangle$ undergoes transformations via multi-layered rotation matrices $U_{rot}(W_L)$ and $CNOT$ entanglement topologies $U_{ent}$:

$$ |\psi_{out}(\theta, W)\rangle = \left( \prod_L U_{ent} U_{rot}(W_L) \right) U_{emb}(\theta) |0\rangle^{\otimes n} $$

The final quantum expectation measurement evaluates the $Pauli-Z$ operator ($\sigma_Z$) on each qubit, squashed into a usable pseudo-probability sequence $Q_i$:

$$ E_i = \langle \psi_{out} | \sigma_Z^{(i)} | \psi_{out} \rangle, \quad Q_i = \frac{E_i + 1}{2} $$

## 3. Quantum-Classical Blended Master Fusion
To maintain clinical stability while leveraging quantum parameters, the final fused network probability $\hat{P}_{fusion}$ utilizes a classical anchoring constant $\lambda$ (empirically derived as $0.6$):

$$ \hat{P}_{fusion} = \lambda P_{cnn} + (1 - \lambda) Q_{vqc} $$
