import torch
import torch.nn.functional
import math

def run(x):
    return torch.nn.functional.conv_transpose2d(x, torch.randn([32, 32, 3, 7]), torch.zeros(32), stride=(1, 1), padding=(1, 3), dilation=1, groups=1)