import torch
import torch.nn.functional
import math

def run(x):
    return torch.nn.functional.conv_transpose3d(x, torch.randn([32, 64, 3, 5, 5]), torch.zeros(64), stride=1, padding=0, dilation=1, groups=1)