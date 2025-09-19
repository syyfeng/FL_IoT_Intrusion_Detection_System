"""
local_model.py
--------------
This file defines the local (device) model used in federated learning.
The DeviceModel is used by each device during local training.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

class DeviceModel(nn.Module):
    def __init__(self, input_dim, num_classes):
        """
        Initialize the DeviceModel with three fully-connected layers.
        
        Args:
            input_dim (int): Number of input features.
            num_classes (int): Number of output classes.
        """
        super(DeviceModel, self).__init__()
        self.fc1 = nn.Linear(input_dim, 500)
        self.fc2 = nn.Linear(500, 500)
        self.fc3 = nn.Linear(500, num_classes)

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
        return self.fc3(x)
