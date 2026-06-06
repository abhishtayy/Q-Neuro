import torch
import torch.nn as nn
import random
from collections import deque

class QNetwork(nn.Module):
    """
    A Neural Network representing the Q-function for the RL agent.
    Given an MRI slice, it outputs Q-values for actions to crop dead-space (like skull).
    Actions: 0: Crop Top, 1: Crop Bottom, 2: Crop Left, 3: Crop Right, 4: Done Scaning
    """
    def __init__(self, input_shape=(3, 224, 224), action_size=5):
        super(QNetwork, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(input_shape[0], 16, kernel_size=8, stride=4),
            nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=4, stride=2),
            nn.ReLU(),
            nn.Conv2d(32, 32, kernel_size=3, stride=1),
            nn.ReLU()
        )
        
        def _get_conv_out(shape):
            o = self.features(torch.zeros(1, *shape))
            return int(torch.prod(torch.tensor(o.size())))

        conv_out_size = _get_conv_out(input_shape)
        
        self.fc = nn.Sequential(
            nn.Linear(conv_out_size, 256),
            nn.ReLU(),
            nn.Linear(256, action_size)
        )

    def forward(self, state):
        x = self.features(state)
        x = x.view(x.size(0), -1)
        return self.fc(x)

class DQNAgent:
    """
    Spawns onto the MRI scan, iteratively cropping to find the precise 
    Region of Interest (e.g., frontal lobe mass) maximizing the Quantum Model's confidence.
    """
    def __init__(self, state_shape=(3, 224, 224), action_size=5):
        self.state_shape = state_shape
        self.action_size = action_size
        self.memory = deque(maxlen=2000)
        self.gamma = 0.95    # discount rate
        self.epsilon = 1.0  # exploration rate
        self.epsilon_min = 0.01
        self.epsilon_decay = 0.995
        self.learning_rate = 0.001
        self.model = QNetwork(state_shape, action_size)
        
    def act(self, state):
        if random.random() <= self.epsilon:
            return random.randrange(self.action_size)
        with torch.no_grad():
            act_values = self.model(state)
        return torch.argmax(act_values[0]).item()
        
    def update_epsilon(self):
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay
