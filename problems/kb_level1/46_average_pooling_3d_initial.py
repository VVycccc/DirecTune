import torch
import torch.nn.functional
import math

def run(x):
    return torch.nn.functional.avg_pool3d(x, kernel_size=3, stride=2, padding=1, dilation=1)