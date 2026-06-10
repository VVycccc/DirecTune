import torch
import torch.nn.functional
import math

def run(x):
    return torch.nn.functional.conv_transpose1d(x, torch.randn([32, 64, 5]), torch.zeros(64), stride=1, padding=0, dilation=3, groups=1)