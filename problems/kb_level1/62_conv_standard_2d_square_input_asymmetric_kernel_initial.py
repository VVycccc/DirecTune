import torch
import torch.nn.functional
import math

def run(x):
    return torch.nn.functional.conv2d(x, torch.randn([64, 32, 5, 9]), torch.zeros(64), stride=1, padding=0, dilation=1, groups=1)