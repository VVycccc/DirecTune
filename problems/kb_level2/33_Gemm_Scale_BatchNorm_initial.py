import torch
import torch.nn as nn

class Model(nn.Module):
    """
    Simple model that performs a GEMM (general matrix multiplication), applies scaling, 
    and then batch normalization.
    """
    def __init__(self, in_features, out_features, scale_shape, eps=1e-5, momentum=0.1):
        super(Model, self).__init__()
        self.gemm = nn.Linear(in_features, out_features)
        self.scale = nn.Parameter(torch.randn(scale_shape))
        self.bn = nn.BatchNorm1d(out_features, eps=eps, momentum=momentum)

    def forward(self, x):
        x = self.gemm(x)
        x = x * self.scale
        x = self.bn(x)
        return x

batch_size = 1024
in_features = 8192
out_features = 8192
scale_shape = (out_features,)

def get_inputs():
    return [torch.rand(batch_size, in_features)]

def get_init_inputs():
    return [in_features, out_features, scale_shape]
# Frozen weights (loaded from .pt at module init):
#   scale: [8192] (float32)
#   gemm.weight: [8192, 8192] (float32)
#   gemm.bias: [8192] (float32)
#   bn.weight: [8192] (float32)
#   bn.bias: [8192] (float32)
#   bn.running_mean: [8192] (float32)
#   bn.running_var: [8192] (float32)
#   bn.num_batches_tracked: [] (int64)

# --- EXPANDED REFERENCE ---
# The actual computation performed by Model.forward().
# Triton kernel should implement equivalent operations using the weight tensors below.

import torch as _torch
_weights_path = "/home/wangyichen/accelopt-triton/problems/kb_level2/33_Gemm_Scale_BatchNorm_weights.pt"
_weights = None
_device = None

def _init_weights(device):
    global _weights, _device
    _weights = {k: v.to(device) for k, v in _torch.load(_weights_path, map_location='cpu', weights_only=True).items()}

def run(x):
    if _weights is None or str(next(iter(_weights.values())).device) != str(x.device):
        _init_weights(x.device)
    bn_bias = _weights['bn.bias']  # [8192]
    bn_num_batches_tracked = _weights['bn.num_batches_tracked']  # []
    bn_running_mean = _weights['bn.running_mean']  # [8192]
    bn_running_var = _weights['bn.running_var']  # [8192]
    bn_weight = _weights['bn.weight']  # [8192]
    gemm_bias = _weights['gemm.bias']  # [8192]
    gemm_weight = _weights['gemm.weight']  # [8192, 8192]
    scale = _weights['scale']  # [8192]

    x = _torch.nn.functional.linear(x, gemm_weight, gemm_bias)
    x = x * scale
    x = _torch.nn.functional.batch_norm(x, running_mean=None, running_var=None, weight=bn_weight, bias=bn_bias, training=True)
    return x
