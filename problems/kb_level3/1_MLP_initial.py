import torch
import torch.nn as nn
import torch.nn.functional as F

class Model(nn.Module):
    def __init__(self, input_size, layer_sizes, output_size):
        """
        :param input_size: The number of input features
        :param layer_sizes: A list of ints containing the sizes of each hidden layer
        :param output_size: The number of output features
        """
        super(Model, self).__init__()
        
        layers = []
        current_input_size = input_size
        
        for layer_size in layer_sizes:
            layers.append(nn.Linear(current_input_size, layer_size))
            layers.append(nn.ReLU())
            current_input_size = layer_size
        
        layers.append(nn.Linear(current_input_size, output_size))
        
        self.network = nn.Sequential(*layers)
    
    def forward(self, x):
        """
        :param x: The input tensor, shape (batch_size, input_size)
        :return: The output tensor, shape (batch_size, output_size)
        """
        return self.network(x)

# Test code
batch_size = 128
input_size = 16384
layer_sizes = [16384, 16384]
output_size = 8192

def get_inputs():
    return [torch.rand(batch_size, input_size)]

def get_init_inputs():
    return [input_size, layer_sizes, output_size]
# Frozen weights (loaded from .pt at module init):
#   network.0.weight: [16384, 16384] (float32)
#   network.0.bias: [16384] (float32)
#   network.2.weight: [16384, 16384] (float32)
#   network.2.bias: [16384] (float32)
#   network.4.weight: [8192, 16384] (float32)
#   network.4.bias: [8192] (float32)

# --- EXPANDED REFERENCE (shows actual computation) ---
# Use this as the reference for kernel generation.
# Triton kernel should implement the same operations using these weight tensors.

import torch as _torch
_weights_path = "/home/wangyichen/accelopt-triton/problems/kb_level3/1_MLP_weights.pt"
_weights = None
_device = None

def _init_weights(device):
    global _weights, _device
    _device = device
    _weights = {k: v.to(device) for k, v in _torch.load(_weights_path, map_location='cpu', weights_only=True).items()}

def run(x):
    if _weights is None or str(next(iter(_weights.values())).device) != str(x.device):
        _init_weights(x.device)
    network_0_bias = _weights['network.0.bias']  # [16384]
    network_0_weight = _weights['network.0.weight']  # [16384, 16384]
    network_2_bias = _weights['network.2.bias']  # [16384]
    network_2_weight = _weights['network.2.weight']  # [16384, 16384]
    network_4_bias = _weights['network.4.bias']  # [8192]
    network_4_weight = _weights['network.4.weight']  # [8192, 16384]

    x = _torch.nn.functional.linear(x, network_0_weight, network_0_bias)
    x = _torch.relu(x)
    x = _torch.nn.functional.linear(x, network_2_weight, network_2_bias)
    x = _torch.relu(x)
    x = _torch.nn.functional.linear(x, network_4_weight, network_4_bias)
    return x
