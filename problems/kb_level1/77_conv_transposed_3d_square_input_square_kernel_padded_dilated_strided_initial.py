import torch
import torch.nn.functional
import math

def run(x):
    return torch.nn.functional.conv_transpose3d(x, torch.randn([32, 64, 3, 3, 3]), torch.zeros(64), stride=2, padding=1, dilation=2, groups=1)