import torch
import torch.nn.functional
import math

def run(x):
    return torch.nn.functional.conv2d(x, torch.randn([96, 3, 11]), torch.zeros(96), stride=4, padding=2, dilation=1, groups=1)