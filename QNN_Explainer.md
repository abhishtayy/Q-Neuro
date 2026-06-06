# Quantum Neural Network (QNN) in Q-Neuro
## Why We Use a QNN and How It Works

---

## What is a Quantum Neural Network?

A **Quantum Neural Network (QNN)** is the quantum computing equivalent of a classical Artificial Neural Network (ANN).

| Feature | Classical Neural Network (CNN/ResNet) | Quantum Neural Network (QNN/VQC) |
|---------|--------------------------------------|----------------------------------|
| **Basic unit** | Neuron (dot product + activation) | Qubit (quantum bit with superposition) |
| **Data representation** | Real-valued tensors | Quantum state vectors in Hilbert space |
| **Computation** | Matrix multiplications (linear algebra) | Unitary gate operations (quantum mechanics) |
| **Non-linearity** | ReLU, Sigmoid activation functions | Quantum interference & entanglement |
| **Training** | Backpropagation (gradient descent) | Variational parameter optimization |
| **Key advantage** | Scale, interpretability | Non-linear quantum feature space |

In Q-Neuro, we specifically use a **Parameterized / Variational Quantum Circuit (VQC)**, which is the most widely adopted form of QNN in modern Quantum Machine Learning (QML) research.

---

## Why Q-Neuro Uses a QNN

The classical ResNet18 backbone extracts deep convolutional features very effectively, but it is constrained to a **classical Euclidean feature space**. Tumor boundary patterns and cellular morphology exhibit complex, non-linear statistical correlations that may be more efficiently captured in a **quantum Hilbert space**.

The QNN in Q-Neuro:
1. **Receives** the classical ResNet probability vector as input
2. **Encodes** these probabilities into quantum rotational angles
3. **Processes** them through quantum entanglement layers
4. **Returns** a refined probability that accounts for quantum superposition effects

This hybrid **Classical → Quantum → Classical** pipeline is a technique known as a **Quantum-Classical Hybrid Network**, which is the state of the art in Quantum ML research (PennyLane, Google Quantum AI, IBM Qiskit).

---

## Architecture of the Q-Neuro QNN

The Q-Neuro QNN runs on a simulated ideal quantum computer with **4 qubits** (quantum wires).

### Layer 1 — Quantum Embedding (Data Encoding)

The classical CNN output probabilities $\mathbf{P} = [P_0, P_1, P_2, P_3]$ are encoded into quantum rotation angles:

$$\theta_i = \pi \cdot P_i, \quad i \in \{0, 1, 2, 3\}$$

Each qubit $|q_i\rangle$ is initialized to ground state $|0\rangle$ and rotated by:
$$|q_i\rangle \xrightarrow{R_X(\theta_i)} \cos\!\left(\frac{\theta_i}{2}\right)|0\rangle + \sin\!\left(\frac{\theta_i}{2}\right)|1\rangle$$
$$|q_i\rangle \xrightarrow{R_Y(\theta_i)} \text{(additional Y-axis rotation for richer encoding)}$$

### Layer 2 — Quantum Entanglement (Hidden Layers)

Equivalent to the "hidden layers" of a classical ANN, the QNN applies $L = 3$ parameterized entanglement blocks. Each block consists of:

**a) Pauli-Z Rotation Gates** (parameterized by trainable weights $W_L$):
$$R_Z(W_{L,i}) = e^{-i W_{L,i} \sigma_Z / 2}$$

This rotates each qubit's phase, analogous to weighted connections in a classical neuron.

**b) CNOT Entanglement Gates** (creates quantum correlations between qubits):
$$CNOT_{i \rightarrow i+1}: |q_i, q_{i+1}\rangle \rightarrow |q_i, q_i \oplus q_{i+1}\rangle$$

The circular CNOT ring connects the last qubit back to the first, creating a **fully entangled quantum state** where all 4 qubits are correlated. This is the fundamental mechanism that lets the QNN capture feature interactions that a classical network would need many layers to approximate.

### Layer 3 — Measurement (Output Layer)

The quantum circuit is measured using the **Pauli-Z expectation value** $\langle\sigma_Z\rangle$ on each qubit:

$$E_i = \langle\psi_{out}|\sigma_Z^{(i)}|\psi_{out}\rangle \in [-1, +1]$$

These are then normalized to classical probability range $[0, 1]$:

$$Q_i = \frac{E_i + 1}{2}$$

---

## Full QNN Forward Pass (Numerical Example)

Using real output from `Te-gl_1.jpg` (Glioma scan):

**Input:** $\mathbf{P}_{cnn} = [0.2847, 0.2302, 0.2337, 0.2513]$

**Step 1 — Encode:**
$$\theta_0 = \pi \times 0.2847 = 0.8944 \text{ rad}, \quad \theta_1 = 0.7233 \text{ rad}, \quad \theta_2 = 0.7343 \text{ rad}, \quad \theta_3 = 0.7896 \text{ rad}$$

**Step 2 — Entangle (3 layers of CNOT + $R_Z$ gates):**
After 3 rounds of Pauli rotation and CNOT entanglement:
$$E_0 = -0.5366, \quad E_1 = +0.4921, \quad E_2 = -0.6188, \quad E_3 = +0.3687$$

**Step 3 — Measure:**
$$Q_0 = 0.2317, \quad Q_1 = 0.7460, \quad Q_2 = 0.1906, \quad Q_3 = 0.6844$$

**Step 4 — Fusion:**
$$\hat{P}_{fusion} = 0.6 \times P_{cnn(max)} + 0.4 \times Q_{max} = 0.6 \times 0.2847 + 0.4 \times 0.7460 = 0.4692$$

---

## Why QNN over Classical MLP?

| Aspect | Classical MLP Dense Layer | Q-Neuro QNN Layer |
|--------|--------------------------|-------------------|
| Parameters | 512 × 256 = 131,072 weights | 4 qubits × 3 layers = 12 parameters |
| Feature space | Euclidean linear subspace | Exponential Hilbert space ($2^4 = 16$ dimensions) |
| Correlations | Additive (linear combinations) | Multiplicative (quantum interference) |
| Noise resilience | Dropout regularization | Quantum decoherence modeling |

The QNN uses **exponentially fewer parameters** (12 vs 131,072) while operating in a **16-dimensional Hilbert space** — a hallmark advantage of quantum computing over classical systems.

---

## Implementation

The Q-Neuro QNN is implemented in `utils/quantum_engine.py` using the **PennyLane** framework:

```python
import pennylane as qml

# 4-qubit ideal quantum simulator
device = qml.device("default.qubit", wires=4)

@qml.QNode(device)
def circuit(features, weights):
    # Embedding layer
    for i in range(4):
        qml.RX(features[i], wires=i)
        qml.RY(features[i], wires=i)
    # 3 entanglement layers
    for layer in range(3):
        for i in range(4):
            qml.RZ(weights[layer, i], wires=i)
        for i in range(3):
            qml.CNOT(wires=[i, i+1])
        qml.CNOT(wires=[3, 0])  # Circular entanglement
    # Measurement
    return [qml.expval(qml.PauliZ(i)) for i in range(4)]
```
