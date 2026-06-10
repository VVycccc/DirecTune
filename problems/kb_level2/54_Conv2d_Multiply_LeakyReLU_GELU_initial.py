import torch
import torch.nn as nn

class Model(nn.Module):
    """
    Model that performs a convolution, multiplies by a learnable scalar, applies LeakyReLU, and then GELU.
    """
    def __init__(self, in_channels, out_channels, kernel_size, multiplier_shape):
        super(Model, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.multiplier = nn.Parameter(torch.randn(multiplier_shape)) 
        self.leaky_relu = nn.LeakyReLU()

    def forward(self, x):
        x = self.conv(x)
        x = x * self.multiplier
        x = self.leaky_relu(x)
        x = torch.nn.functional.gelu(x)
        return x

batch_size = 64
in_channels = 64
out_channels = 64
height, width = 256, 256
kernel_size = 3
multiplier_shape = (out_channels, 1, 1)

def get_inputs():
    return [torch.rand(batch_size, in_channels, height, width)]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size, multiplier_shape]
# Frozen weights (loaded from .pt at module init):
#   multiplier: [64, 1, 1] (float32)
#   conv.weight: [64, 64, 3, 3] (float32)
#   conv.bias: [64] (float32)

# --- EXPANDED REFERENCE ---
# The actual computation performed by Model.forward().
# Triton kernel should implement equivalent operations using the weight tensors below.

import torch as _torch
_weights_path = "/home/wangyichen/accelopt-triton/problems/kb_level2/54_Conv2d_Multiply_LeakyReLU_GELU_weights.pt"
_weights = None
_device = None

def _init_weights(device):
    global _weights, _device
    _weights = {k: v.to(device) for k, v in _torch.load(_weights_path, map_location='cpu', weights_only=True).items()}

def run(x):
    if _weights is None or str(next(iter(_weights.values())).device) != str(x.device):
        _init_weights(x.device)
    conv_bias = _weights['conv.bias']  # [64]
    conv_weight = _weights['conv.weight']  # [64, 64, 3, 3]
    multiplier = _weights['multiplier']  # [64, 1, 1]

    x = _torch.nn.functional.conv2d(x, conv_weight, conv_bias)
    x = x * multiplier
    x = _torch.nn.functional.leaky_relu(x)
    x = _torch.nn.functional.gelu(x)
    return x
