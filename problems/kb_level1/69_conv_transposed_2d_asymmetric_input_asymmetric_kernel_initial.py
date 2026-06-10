import torch
import torch.nn.functional
import math

def run(x):
    return torch.nn.functional.conv_transpose2d(x, torch.randn([64, 128, 3, 5]), torch.zeros(128), stride=1, padding=0, dilation=1, groups=1)