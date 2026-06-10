import torch
import torch.nn.functional
import math

def run(x):
    return torch.nn.functional.conv_transpose3d(x, torch.randn([32, 16, 3, 5, 7]), torch.zeros(16), stride=1, padding=0, dilation=1, groups=1)