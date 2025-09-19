"""
global_model.py
---------------
This file defines the global (server) model used for federated learning.
The ServerModel is used in the FedKD-Prox simulation.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

class ServerModel(nn.Module):
    def __init__(self, input_dim, num_classes):
        """
        Initialize the ServerModel with multiple fully-connected layers.
        
        Args:
            input_dim (int): Number of input features.
            num_classes (int): Number of output classes.
        """
        super(ServerModel, self).__init__()
        self.fc1 = nn.Linear(input_dim, 500)
        self.fc2 = nn.Linear(500, 500)
        self.fc3 = nn.Linear(500, 500)
        self.fc4 = nn.Linear(500, 500)
        self.fc5 = nn.Linear(500, 500)
        self.out = nn.Linear(500, num_classes)

    def forward(self, x):
        """
        Forward pass through the network.
        
        Args:
            x (Tensor): Input tensor.
            
        Returns:
            Tensor: Output logits.
        """
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = F.relu(self.fc3(x))
        x = F.relu(self.fc4(x))
        x = F.relu(self.fc5(x))
        return self.out(x)
