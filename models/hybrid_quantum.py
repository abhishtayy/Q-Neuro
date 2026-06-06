import torch
import torch.nn as nn
import torchvision.models as models
import pennylane as qml

n_qubits = 8
# Using default.qubit for standard CPU simulation. Switch to lightning.gpu if available
dev = qml.device("default.qubit", wires=n_qubits)

@qml.qnode(dev, interface="torch")
def quantum_circuit(inputs, weights):
    # Data encoding: map the 8 purely classical MRI features to the 8 qubits
    qml.AngleEmbedding(inputs, wires=range(n_qubits))
    # Entangled quantum layers to delineate between tumor boundaries
    qml.BasicEntanglerLayers(weights, wires=range(n_qubits))
    # Measurement in the Pauli-Z basis
    return [qml.expval(qml.PauliZ(wires=i)) for i in range(n_qubits)]

class QuantumLayer(nn.Module):
    def __init__(self, n_qubits=8, n_layers=4):
        super(QuantumLayer, self).__init__()
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        # Random initial weights for the neuro-quantum layer
        weight_shapes = {"weights": (n_layers, n_qubits)}
        self.qlayer = qml.qnn.TorchLayer(quantum_circuit, weight_shapes)
        
    def forward(self, x):
        return self.qlayer(x)

class HybridQuantumModel(nn.Module):
    def __init__(self, n_layers=4):
        super(HybridQuantumModel, self).__init__()
        # Classical Visual Cortex (Tuned for Brain MRIs)
        self.resnet = models.resnet18(pretrained=True)
        # Unfreeze more layers for better fine-tuning (15 layers)
        for param in list(self.resnet.parameters())[:-15]:
            param.requires_grad = False
            
        # Shrinking to 8-dimensional vector for the QNN
        self.resnet.fc = nn.Linear(self.resnet.fc.in_features, 8)
        
        # The Quantum Node (8 qubits)
        self.quantum = QuantumLayer(n_qubits=8, n_layers=n_layers)
        
        # Final Softmax head: 4 Tumor/Healthy classes + Dropout for accuracy
        self.classifier = nn.Sequential(
            nn.Dropout(p=0.4),
            nn.Linear(8, 4),
            nn.Softmax(dim=1)
        )
        
    def forward(self, x):
        # 1. Classical extraction (8D representation of Brain tissue)
        x = self.resnet(x)
        # 2. Map to Quantum circuit
        x = self.quantum(x)
        # 3. Final classification head
        probs = self.classifier(x)
        return probs

if __name__ == "__main__":
    model = HybridQuantumModel()
    test_tensor = torch.randn(1, 3, 224, 224) # Simulating a 3-channel (or pseudocolor) MRI slice
    print("Testing forward pass (MRI):", model(test_tensor))
