import torch
import torch.nn as nn

class Model(nn.Module):
    """
    Model that performs a matrix multiplication, subtraction, multiplication, and ReLU activation.
    """
    def __init__(self, in_features, out_features, subtract_value, multiply_value):
        super(Model, self).__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.subtract_value = subtract_value
        self.multiply_value = multiply_value

    def forward(self, x):
        x = self.linear(x)
        x = x - self.subtract_value
        x = x * self.multiply_value
        x = torch.relu(x)
        return x

batch_size = 1024
in_features = 8192
out_features = 8192
subtract_value = 2.0
multiply_value = 1.5

def get_inputs():
    return [torch.rand(batch_size, in_features)]

def get_init_inputs():
    return [in_features, out_features, subtract_value, multiply_value]
# Frozen weights (loaded from .pt at module init):
#   linear.weight: [8192, 8192] (float32)
#   linear.bias: [8192] (float32)

# --- EXPANDED REFERENCE ---
# run() 调用原始 Model.forward() 作为验证 ground truth（PyTorch 保证正确）。
# 写 Triton kernel 时注意：
#   - 不要照抄 nn.Module / Model.load_state_dict（anti_pytorch_check 禁止）
#   - 权重从 _weights_path 用 torch.load 加载并缓存（首次 load 后复用，避免每次 load 慢 20×）
#   - 权重 key 对应 Model.__init__ 的 self.xxx（如 self.gemm.weight → _weights['gemm.weight']）
import torch as _torch

_weights_path = "/home/wangyichen/accelopt-triton/problems/kb_level2/9_Matmul_Subtract_Multiply_ReLU_weights.pt"
_model_cache = None
_model_device = None

def run(x):
    global _model_cache, _model_device
    if _model_cache is None or _model_device != str(x.device):
        _model_cache = Model(*get_init_inputs())
        _model_cache.load_state_dict(_torch.load(_weights_path, map_location='cpu', weights_only=True))
        _model_cache = _model_cache.to(x.device).eval()
        _model_device = str(x.device)
    return _model_cache(x)
