import torch
import torch.nn as nn

class Model(nn.Module):
    """
    Model that performs a 3D transposed convolution, scales the output, applies batch normalization, 
    and then performs global average pooling. 
    """
    def __init__(self, in_channels, out_channels, kernel_size, scale_factor, eps=1e-5, momentum=0.1):
        super(Model, self).__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size)
        self.scale_factor = scale_factor
        self.batch_norm = nn.BatchNorm3d(out_channels, eps=eps, momentum=momentum)
        self.global_avg_pool = nn.AdaptiveAvgPool3d((1, 1, 1))

    def forward(self, x):
        x = self.conv_transpose(x)
        x = x * self.scale_factor
        x = self.batch_norm(x)
        x = self.global_avg_pool(x)
        return x

batch_size = 16
in_channels = 64
out_channels = 128
depth, height, width = 16, 32, 32
kernel_size = 5
scale_factor = 2.0

def get_inputs():
    return [torch.rand(batch_size, in_channels, depth, height, width)]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size, scale_factor]
# Frozen weights (loaded from .pt at module init):
#   conv_transpose.weight: [64, 128, 5, 5, 5] (float32)
#   conv_transpose.bias: [128] (float32)
#   batch_norm.weight: [128] (float32)
#   batch_norm.bias: [128] (float32)
#   batch_norm.running_mean: [128] (float32)
#   batch_norm.running_var: [128] (float32)
#   batch_norm.num_batches_tracked: [] (int64)

# --- EXPANDED REFERENCE ---
# run() 调用原始 Model.forward() 作为验证 ground truth（PyTorch 保证正确）。
# 写 Triton kernel 时注意：
#   - 不要照抄 nn.Module / Model.load_state_dict（anti_pytorch_check 禁止）
#   - 权重从 _weights_path 用 torch.load 加载并缓存（首次 load 后复用，避免每次 load 慢 20×）
#   - 权重 key 对应 Model.__init__ 的 self.xxx（如 self.gemm.weight → _weights['gemm.weight']）
import torch as _torch

_weights_path = "/home/wangyichen/accelopt-triton/problems/kb_level2/77_ConvTranspose3d_Scale_BatchNorm_GlobalAvgPool_weights.pt"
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
