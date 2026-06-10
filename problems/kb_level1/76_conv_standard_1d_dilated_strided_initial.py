import torch
import torch.nn.functional
import math

def run(x):
    return torch.nn.functional.conv1d(x, torch.randn([128, 64, 3]), torch.zeros(128), stride=3, padding=0, dilation=4, groups=1)