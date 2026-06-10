import torch
import torch.nn.functional
import math

def run(x):
    return torch.nn.functional.conv2d(x, torch.randn([128, 1, 3, 3]), torch.zeros(128), stride=1, padding=0, dilation=1, groups=128)