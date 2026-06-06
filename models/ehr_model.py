import torch
import torch.nn as nn
import pandas as pd

class EHRBrain(nn.Module):
    """
    A 3-layer MLP that ingests patient neurological metadata to generate a Baseline Risk.
    Neurology specific Input features: 
    - Age (normalized)
    - Family History of Gliomas (0/1)
    - Previous Radiation Exposure to Head/Neck (0/1)
    """
    def __init__(self, input_dim=3, hidden_dim=16, output_dim=1):
        super(EHRBrain, self).__init__()
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, output_dim),
            nn.Sigmoid() # Output probabilty of Baseline Risk for neuro-oncology
        )
        
    def forward(self, x):
        return self.mlp(x)

if __name__ == "__main__":
    ehr = EHRBrain()
    # e.g. 50 years old, positive family history, no radiation
    sample_patient = torch.tensor([[0.50, 1.0, 0.0]]) 
    risk = ehr(sample_patient)
    print("Baseline Brain Tumor Risk:", risk.item())
