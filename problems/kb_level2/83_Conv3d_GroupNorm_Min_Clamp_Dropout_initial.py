import torch
import torch.nn as nn

class Model(nn.Module):
    """
    Model that performs a 3D convolution, applies Group Normalization, minimum, clamp, and dropout.
    """
    def __init__(self, in_channels, out_channels, kernel_size, groups, min_value, max_value, dropout_p):
        super(Model, self).__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size)
        self.norm = nn.GroupNorm(groups, out_channels)
        self.dropout = nn.Dropout(dropout_p)

    def forward(self, x):
        x = self.conv(x)
        x = self.norm(x)
        x = torch.min(x, torch.tensor(min_value, device=x.device))
        x = torch.clamp(x, min=min_value, max=max_value)
        x = self.dropout(x)
        return x

batch_size = 128
in_channels = 3
out_channels = 16
depth, height, width = 16, 64, 64
kernel_size = 3
groups = 8
min_value = 0.0
max_value = 1.0
dropout_p = 0.2

def get_inputs():
    return [torch.rand(batch_size, in_channels, depth, height, width)]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size, groups, min_value, max_value, dropout_p]
# Frozen weights (loaded from .pt at module init):
#   conv.weight: [16, 3, 3, 3, 3] (float32)
#   conv.bias: [16] (float32)
#   norm.weight: [16] (float32)
#   norm.bias: [16] (float32)

# --- EXPANDED REFERENCE ---
# run() 调用原始 Model.forward() 作为验证 ground truth（PyTorch 保证正确）。
# 写 Triton kernel 时注意：
#   - 不要照抄 nn.Module / Model.load_state_dict（anti_pytorch_check 禁止）
#   - 权重从 _weights_path 用 torch.load 加载并缓存（首次 load 后复用，避免每次 load 慢 20×）
#   - 权重 key 对应 Model.__init__ 的 self.xxx（如 self.gemm.weight → _weights['gemm.weight']）
import torch as _torch

_weights_path = "/home/wangyichen/accelopt-triton/problems/kb_level2/83_Conv3d_GroupNorm_Min_Clamp_Dropout_weights.pt"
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
