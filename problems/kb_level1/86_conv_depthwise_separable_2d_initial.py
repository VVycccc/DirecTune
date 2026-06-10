import torch
import torch.nn.functional
import math

def run(x):
    return torch.nn.functional.conv2d(x, torch.randn([64, 1, 3]), torch.zeros(64), stride=1, padding=1, dilation=1, groups=64)
    return torch.nn.functional.conv2d(x, torch.randn([128, 64, 1]), torch.zeros(128), stride=1, padding=0, dilation=1, groups=1)