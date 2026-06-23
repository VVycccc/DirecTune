import torch
import torch.nn as nn

class Model(nn.Module):
    """
    Model that performs a transposed convolution, global average pooling, adds a bias, applies log-sum-exp, sum, and multiplication.
    """
    def __init__(self, in_channels, out_channels, kernel_size, bias_shape):
        super(Model, self).__init__()
        self.conv_transpose = nn.ConvTranspose2d(in_channels, out_channels, kernel_size)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        x = self.conv_transpose(x)
        x = torch.mean(x, dim=(2, 3), keepdim=True)  # Global average pooling
        x = x + self.bias
        x = torch.logsumexp(x, dim=1, keepdim=True)  # Log-sum-exp
        x = torch.sum(x, dim=(2, 3))  # Sum
        x = x * 10.0  # Multiplication
        return x

batch_size = 16
in_channels = 64
out_channels = 128
height = width = 512
kernel_size = 3
bias_shape = (out_channels, 1, 1)

def get_inputs():
    return [torch.rand(batch_size, in_channels, height, width)]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size, bias_shape]
# Frozen weights (loaded from .pt at module init):
#   bias: [128, 1, 1] (float32)
#   conv_transpose.weight: [64, 128, 3, 3] (float32)
#   conv_transpose.bias: [128] (float32)

# --- EXPANDED REFERENCE ---
# run() 调用原始 Model.forward() 作为验证 ground truth（PyTorch 保证正确）。
# 写 Triton kernel 时注意：
#   - 不要照抄 nn.Module / Model.load_state_dict（anti_pytorch_check 禁止）
#   - 权重从 _weights_path 用 torch.load 加载并缓存（首次 load 后复用，避免每次 load 慢 20×）
#   - 权重 key 对应 Model.__init__ 的 self.xxx（如 self.gemm.weight → _weights['gemm.weight']）
import torch as _torch

_weights_path = "/home/wangyichen/accelopt-triton/problems/kb_level2/42_ConvTranspose2d_GlobalAvgPool_BiasAdd_LogSumExp_Sum_Multiply_weights.pt"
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
