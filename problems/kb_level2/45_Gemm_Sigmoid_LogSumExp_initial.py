import torch
import torch.nn as nn

class Model(nn.Module):
    """
    Model that performs a matrix multiplication (Gemm), applies Sigmoid,
    another Gemm, and computes LogSumExp over features.
    """
    def __init__(self, input_size, hidden_size, output_size):
        super(Model, self).__init__()
        self.linear1 = nn.Linear(input_size, hidden_size)
        self.linear2 = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        x = self.linear1(x)
        x = torch.sigmoid(x)
        x = self.linear2(x)
        x = torch.logsumexp(x, dim=1)  # compute LogSumExp over features per sample
        return x

batch_size = 16384
input_size = 2048
hidden_size = 4096
output_size = 1024

def get_inputs():
    return [torch.rand(batch_size, input_size)]

def get_init_inputs():
    return [input_size, hidden_size, output_size]

# Frozen weights (loaded from .pt at module init):
#   linear1.weight: [4096, 2048] (float32)
#   linear1.bias: [4096] (float32)
#   linear2.weight: [1024, 4096] (float32)
#   linear2.bias: [1024] (float32)

# --- EXPANDED REFERENCE ---
# The actual computation performed by Model.forward().
# Triton kernel should implement equivalent operations using the weight tensors below.

import torch as _torch
_weights_path = "/home/wangyichen/accelopt-triton/problems/kb_level2/45_Gemm_Sigmoid_LogSumExp_weights.pt"
_weights = None
_device = None

def _init_weights(device):
    global _weights, _device
    _weights = {k: v.to(device) for k, v in _torch.load(_weights_path, map_location='cpu', weights_only=True).items()}

def run(x):
    if _weights is None or str(next(iter(_weights.values())).device) != str(x.device):
        _init_weights(x.device)
    linear1_bias = _weights['linear1.bias']  # [4096]
    linear1_weight = _weights['linear1.weight']  # [4096, 2048]
    linear2_bias = _weights['linear2.bias']  # [1024]
    linear2_weight = _weights['linear2.weight']  # [1024, 4096]

    x = _torch.nn.functional.linear(x, linear1_weight, linear1_bias)
    x = _torch.sigmoid(x)
    x = _torch.nn.functional.linear(x, linear2_weight, linear2_bias)
    x = _torch.logsumexp(x, dim=1)  # compute LogSumExp over features per sample
    return x
