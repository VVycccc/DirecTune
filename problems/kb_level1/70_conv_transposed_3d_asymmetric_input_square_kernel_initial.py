import torch
import torch.nn.functional
import math

def run(x):
    return torch.nn.functional.conv_transpose3d(x, torch.randn([48, 24, 3, 3, 3]), torch.zeros(24), stride=1, padding=0, dilation=1, groups=1)